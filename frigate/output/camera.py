"""Handle outputting individual cameras via jsmpeg."""

import logging
import queue
import subprocess as sp
import threading
from multiprocessing.synchronize import Event as MpEvent
from typing import Any, Optional

from frigate.config import CameraConfig, FfmpegConfig, FrigateConfig
from frigate.config.camera.encode import EncodeHardwareConfig
from frigate.ffmpeg_presets import (
    EncodeTypeEnum,
    parse_preset_hardware_acceleration_encode,
)
from frigate.output.ws_auth import ws_has_camera_access

logger = logging.getLogger(__name__)


class FFMpegConverter(threading.Thread):
    def __init__(
        self,
        camera: str,
        ffmpeg: FfmpegConfig,
        input_queue: queue.Queue,
        stop_event: MpEvent,
        in_width: int,
        in_height: int,
        out_width: int,
        out_height: int,
        quality: int,
        encode_config: Optional[EncodeHardwareConfig] = None,
    ):
        super().__init__(name=f"{camera}_output_converter")
        self.camera = camera
        self.input_queue = input_queue
        self.stop_event = stop_event

        if (
            encode_config
            and isinstance(encode_config.hwaccel_args, str)
            and encode_config.hwaccel_args
            and encode_config.hwaccel_args != "default"
            and encode_config.hwaccel_args not in ["", "auto"]
        ):
            input_args = (
                f"-threads 1 -f rawvideo -pix_fmt yuv420p"
                f" -video_size {in_width}x{in_height} -i pipe:"
            )
            output_args = f"-threads 1 -f mpegts -s {out_width}x{out_height} pipe:"
            ffmpeg_cmd_str = parse_preset_hardware_acceleration_encode(
                ffmpeg.ffmpeg_path,
                encode_config.hwaccel_args,
                input=input_args,
                output=output_args,
                type=EncodeTypeEnum.birdseye,
                gpu=encode_config.gpu,
            )
            ffmpeg_cmd = ffmpeg_cmd_str.split(" ")
        else:
            ffmpeg_cmd = [
                ffmpeg.ffmpeg_path,
                "-threads",
                "1",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "yuv420p",
                "-video_size",
                f"{in_width}x{in_height}",
                "-i",
                "pipe:",
                "-threads",
                "1",
                "-f",
                "mpegts",
                "-s",
                f"{out_width}x{out_height}",
                "-codec:v",
                "mpeg1video",
                "-q",
                f"{quality}",
                "-bf",
                "0",
                "pipe:",
            ]

        self.process = sp.Popen(
            ffmpeg_cmd,
            stdout=sp.PIPE,
            stderr=sp.DEVNULL,
            stdin=sp.PIPE,
            start_new_session=True,
        )

    def __write(self, b: bytes) -> None:
        assert self.process.stdin is not None
        self.process.stdin.write(b)

    def read(self, length: int) -> Any:
        try:
            return self.process.stdout.read1(length)  # type: ignore[union-attr]
        except ValueError:
            return False

    def exit(self) -> None:
        from frigate.util.nvenc_session import release_nvenc_session

        self.process.terminate()

        try:
            self.process.communicate(timeout=30)
        except sp.TimeoutExpired:
            self.process.kill()
            self.process.communicate()

        release_nvenc_session()

    def run(self) -> None:
        while not self.stop_event.is_set():
            try:
                frame = self.input_queue.get(True, timeout=1)
                self.__write(frame)
            except queue.Empty:
                pass

        self.exit()


class BroadcastThread(threading.Thread):
    def __init__(
        self,
        camera: str,
        converter: FFMpegConverter,
        websocket_server: Any,
        stop_event: MpEvent,
        config: FrigateConfig,
    ):
        super().__init__()
        self.camera = camera
        self.converter = converter
        self.websocket_server = websocket_server
        self.stop_event = stop_event
        self.config = config

    def run(self) -> None:
        while not self.stop_event.is_set():
            buf = self.converter.read(65536)
            if buf:
                manager = self.websocket_server.manager
                with manager.lock:
                    websockets = manager.websockets.copy()
                    ws_iter = iter(websockets.values())

                for ws in ws_iter:
                    if (
                        not ws.terminated
                        and ws.environ["PATH_INFO"] == f"/{self.camera}"
                        and ws_has_camera_access(ws, self.camera, self.config)
                    ):
                        try:
                            ws.send(buf, binary=True)
                        except ValueError:
                            pass
                        except (BrokenPipeError, ConnectionResetError) as e:
                            logger.debug(f"Websocket unexpectedly closed {e}")
            elif self.converter.process.poll() is not None:
                break


class JsmpegCamera:
    def __init__(
        self,
        config: CameraConfig,
        frigate_config: FrigateConfig,
        stop_event: MpEvent,
        websocket_server: Any,
    ) -> None:
        self.config = config
        self.input: queue.Queue[bytes] = queue.Queue(maxsize=config.detect.fps)
        width = int(
            config.live.height * (config.frame_shape[1] / config.frame_shape[0])
        )

        # Use the camera's ffmpeg hwaccel args for live encoding when available
        encode_config = EncodeHardwareConfig(
            hwaccel_args=config.ffmpeg.hwaccel_args,
            gpu=0,
        )
        self.converter = FFMpegConverter(
            config.name or "",
            config.ffmpeg,
            self.input,
            stop_event,
            config.frame_shape[1],
            config.frame_shape[0],
            width,
            config.live.height,
            config.live.quality,
            encode_config=encode_config,
        )
        self.broadcaster = BroadcastThread(
            config.name or "",
            self.converter,
            websocket_server,
            stop_event,
            frigate_config,
        )

        self.converter.start()
        self.broadcaster.start()

    def write_frame(self, frame_bytes: bytes) -> None:
        try:
            self.input.put_nowait(frame_bytes)
        except queue.Full:
            pass

    def stop(self) -> None:
        self.converter.join()
        self.broadcaster.join()
