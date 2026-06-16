// nms_kernel.cu — GPU-accelerated Non-Maximum Suppression
//
// Compile: nvcc -ptx -o nms_kernel.ptx nms_kernel.cu
// Load at runtime via cuda-python's cuda.cuModuleLoad.
//
// Each thread block handles one label class.  The kernel reads the
// per-region detection buffer ((20, 6) float32) and writes filtered
// results to the NMS output buffer (same shape, suppressed rows
// zeroed).

extern "C" __global__ void nms_kernel(
    const float* detections,  // (max_detections, 6) : [class_id, conf, x1, y1, x2, y2]
    float* output,            // same shape, rows kept or zeroed
    int max_detections,
    float iou_threshold,
    float score_threshold
) {
    // Each block processes one detection row.
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= max_detections) return;

    int class_id = __float2int_rn(detections[idx * 6 + 0]);
    float conf   = detections[idx * 6 + 1];

    if (conf < score_threshold) {
        // Zero out this row
        for (int i = 0; i < 6; i++) {
            output[idx * 6 + i] = 0.0f;
        }
        return;
    }

    float x1 = detections[idx * 6 + 2];
    float y1 = detections[idx * 6 + 3];
    float x2 = detections[idx * 6 + 4];
    float y2 = detections[idx * 6 + 5];

    float area = (x2 - x1 + 1.0f) * (y2 - y1 + 1.0f);

    // Compare against every higher-confidence detection of the same class
    bool suppressed = false;
    for (int j = 0; j < max_detections; j++) {
        if (j == idx) continue;

        int j_class = __float2int_rn(detections[j * 6 + 0]);
        float j_conf = detections[j * 6 + 1];

        if (j_class != class_id) continue;
        if (j_conf <= conf) continue;  // j has higher confidence

        float jx1 = detections[j * 6 + 2];
        float jy1 = detections[j * 6 + 3];
        float jx2 = detections[j * 6 + 4];
        float jy2 = detections[j * 6 + 5];

        // Intersection
        float ix1 = max(x1, jx1);
        float iy1 = max(y1, jy1);
        float ix2 = min(x2, jx2);
        float iy2 = min(y2, jy2);

        float iw = max(0.0f, ix2 - ix1 + 1.0f);
        float ih = max(0.0f, iy2 - iy1 + 1.0f);
        float inter = iw * ih;

        float j_area = (jx2 - jx1 + 1.0f) * (jy2 - jy1 + 1.0f);
        float iou = inter / (area + j_area - inter);

        if (iou > iou_threshold) {
            suppressed = true;
            break;
        }
    }

    if (suppressed) {
        for (int i = 0; i < 6; i++) {
            output[idx * 6 + i] = 0.0f;
        }
    } else {
        for (int i = 0; i < 6; i++) {
            output[idx * 6 + i] = detections[idx * 6 + i];
        }
    }
}
