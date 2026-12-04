/* Auto-generated scaler parameters for RANDOMFOREST ONNX inference on AOSP/RP5 */
#ifndef RANDOMFOREST_PARAMS_H
#define RANDOMFOREST_PARAMS_H

#define RANDOMFOREST_NUM_FEATURES 15

static const char* RANDOMFOREST_FEATURE_NAMES[] = {
    "tap_regularity",
    "duty_cycle",
    "latency_volatility",
    "mean_x_mm",
    "burstiness_score",
    "click_duration_s",
    "start_y_mm",
    "start_x_mm",
    "end_x_mm",
    "end_y_mm",
    "click_latency_s",
    "mean_y_mm",
    "e2e_intercept_mm",
    "max_deviation_mm",
    "avg_vel_mm_s",
};

static const float RANDOMFOREST_MEAN[] = {
1.093698, 0.149863, 2.345489, 67.689245, -0.027454, 0.232641, 34.311181, 67.254430, 68.004052, 33.973364, 1.804299, 33.938818, 63.055252, 6.390203, 272.841677
};

static const float RANDOMFOREST_SCALE[] = {
0.659239, 0.071076, 5.681184, 54.610458, 0.248132, 0.274970, 28.122118, 57.077253, 58.348214, 28.274666, 3.473307, 27.576912, 667.843656, 16.341720, 517.931286
};

#endif /* RANDOMFOREST_PARAMS_H */
