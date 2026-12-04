/* Auto-generated scaler parameters for TRANSFORMER TFLite inference on AOSP/RP5 */
#ifndef TRANSFORMER_PARAMS_H
#define TRANSFORMER_PARAMS_H

#define TRANSFORMER_NUM_FEATURES 10

static const char* TRANSFORMER_FEATURE_NAMES[] = {
    "tap_regularity",
    "duty_cycle",
    "latency_volatility",
    "mean_x_mm",
    "burstiness_score",
    "click_duration_s",
    "start_x_mm",
    "end_y_mm",
    "end_x_mm",
    "click_latency_s",
};

static const float TRANSFORMER_MEAN[] = {
1.101114, 0.146476, 2.354025, 66.794113, -0.021093, 0.199403, 65.994442, 33.423360, 67.029526, 2.183231
};

static const float TRANSFORMER_SCALE[] = {
0.647013, 0.070315, 5.540791, 53.318240, 0.243060, 0.246476, 56.794635, 28.328709, 58.079546, 4.724100
};

#endif /* TRANSFORMER_PARAMS_H */
