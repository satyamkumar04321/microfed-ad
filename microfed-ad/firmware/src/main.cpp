/**
 * MicroFed-AD: ESP32-S3 Edge Anomaly Detection Firmware (TFLite Micro)
 *
 * Pipeline:
 *   SPIFFS model load (C header fallback) -> 24-step sliding ring buffer ->
 *   MinMax normalize -> INT8 quantize -> TFLite Micro Invoke() ->
 *   dequantize -> MAE reconstruction error -> threshold judgment -> Serial JSON
 */

#include <Arduino.h>
#include <FS.h>
#include <SPIFFS.h>
#include <esp_heap_caps.h>
#include <esp_timer.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

#include <Chirale_TensorFlowLite.h>
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

#if defined(MODEL_LSTM_AE)
  #include "lstm_ae_model.h"
  #define MODEL_NAME            "lstm_ae"
  #define SPIFFS_MODEL_PATH     "/lstm_ae_int8.tflite"
  #define USE_PSRAM_ARENA       1
  static constexpr int kWindowSize       = kLstmAeWindowSize;
  static constexpr int kNumFeatures      = kLstmAeNumFeatures;
  static constexpr int kArenaBytes       = kLstmAeRecommendedArenaBytes;
  static constexpr float kThreshold      = kLstmAeAnomalyThreshold;
  static constexpr float kInScale        = kLstmAeInputScale;
  static constexpr int kInZeroPoint      = kLstmAeInputZeroPoint;
  static constexpr float kOutScale       = kLstmAeOutputScale;
  static constexpr int kOutZeroPoint     = kLstmAeOutputZeroPoint;
  static const float* kFeatMin           = kLstmAeFeatureMin;
  static const float* kFeatMax           = kLstmAeFeatureMax;
  static const unsigned char* kFallbackData = g_lstmae_model_data;
  static const unsigned int kFallbackLen    = g_lstmae_model_data_len;
#else
  #include "conv_ae_model.h"
  #define MODEL_NAME            "conv_ae"
  #define SPIFFS_MODEL_PATH     "/conv_ae_int8.tflite"
  #define USE_PSRAM_ARENA       0
  static constexpr int kWindowSize       = kConvAeWindowSize;
  static constexpr int kNumFeatures      = kConvAeNumFeatures;
  static constexpr int kArenaBytes       = kConvAeRecommendedArenaBytes;
  static constexpr float kThreshold      = kConvAeAnomalyThreshold;
  static constexpr float kInScale        = kConvAeInputScale;
  static constexpr int kInZeroPoint      = kConvAeInputZeroPoint;
  static constexpr float kOutScale       = kConvAeOutputScale;
  static constexpr int kOutZeroPoint     = kConvAeOutputZeroPoint;
  static const float* kFeatMin           = kConvAeFeatureMin;
  static const float* kFeatMax           = kConvAeFeatureMax;
  static const unsigned char* kFallbackData = g_convae_model_data;
  static const unsigned int kFallbackLen    = g_convae_model_data_len;
#endif

static uint8_t* g_model_buffer = nullptr;
static size_t g_model_len = 0;
static const tflite::Model* g_model = nullptr;
static uint8_t* g_tensor_arena = nullptr;
static tflite::MicroInterpreter* g_interpreter = nullptr;
static TfLiteTensor* g_input = nullptr;
static TfLiteTensor* g_output = nullptr;

static float g_ring_buf[kWindowSize][kNumFeatures];
static int g_write_idx = 0;
static int g_samples_seen = 0;
static uint32_t g_window_id = 0;
static bool g_loaded_from_spiffs = false;

static inline float clampf(float x, float lo, float hi) {
  return x < lo ? lo : (x > hi ? hi : x);
}

static inline int8_t quantize_int8(float x, float scale, int zero_point) {
  int32_t q = static_cast<int32_t>(roundf(x / scale)) + zero_point;
  return static_cast<int8_t>(q < -128 ? -128 : (q > 127 ? 127 : q));
}

static inline float dequantize_int8(int8_t q, float scale, int zero_point) {
  return (static_cast<int32_t>(q) - zero_point) * scale;
}

static bool load_model_from_spiffs_or_fallback() {
#if defined(TFLITE_USE_SPIFFS)
  if (SPIFFS.begin(true) && SPIFFS.exists(SPIFFS_MODEL_PATH)) {
    File f = SPIFFS.open(SPIFFS_MODEL_PATH, "r");
    if (f && f.size() > 0) {
      g_model_len = f.size();
      uint32_t caps = USE_PSRAM_ARENA ? MALLOC_CAP_SPIRAM : (MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
      g_model_buffer = static_cast<uint8_t*>(heap_caps_malloc(g_model_len, caps));
      if (!g_model_buffer) g_model_buffer = static_cast<uint8_t*>(malloc(g_model_len));
      if (g_model_buffer && f.read(g_model_buffer, g_model_len) == g_model_len) {
        f.close();
        g_loaded_from_spiffs = true;
        return true;
      }
      f.close();
    }
  }
#endif
  g_model_buffer = const_cast<uint8_t*>(kFallbackData);
  g_model_len = kFallbackLen;
  g_loaded_from_spiffs = false;
  return true;
}

static bool init_tflite_micro() {
  if (!load_model_from_spiffs_or_fallback()) return false;
  g_model = tflite::GetModel(g_model_buffer);
  if (g_model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.printf("{\"error\":\"schema_mismatch\",\"got\":%d}\n", g_model->version());
    return false;
  }

#if USE_PSRAM_ARENA
  uint32_t arena_caps = psramFound() ? (MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT) : (MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
#else
  uint32_t arena_caps = MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT;
#endif
  g_tensor_arena = static_cast<uint8_t*>(heap_caps_aligned_alloc(16, kArenaBytes, arena_caps));
  if (!g_tensor_arena) {
    Serial.printf("{\"error\":\"arena_alloc_failed\",\"bytes\":%d}\n", kArenaBytes);
    return false;
  }

  static tflite::MicroMutableOpResolver<12> resolver;
  resolver.AddConv2D();
  resolver.AddFullyConnected();
  resolver.AddReshape();
  resolver.AddResizeNearestNeighbor();
  resolver.AddRelu();
  resolver.AddLogistic();
  resolver.AddTanh();
  resolver.AddMul();
  resolver.AddAdd();
  resolver.AddSlice();
  resolver.AddConcatenation();

  static tflite::MicroInterpreter static_interpreter(g_model, resolver, g_tensor_arena, kArenaBytes);
  g_interpreter = &static_interpreter;
  if (g_interpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("{\"error\":\"allocate_tensors_failed\"}");
    return false;
  }
  g_input = g_interpreter->input(0);
  g_output = g_interpreter->output(0);
  return true;
}

static bool parse_serial_sample(float out[kNumFeatures]) {
  if (!Serial.available()) return false;
  String line = Serial.readStringUntil('\n');
  line.trim();
  if (line.length() == 0) return false;
  int start = 0;
  for (int c = 0; c < kNumFeatures; ++c) {
    int comma = line.indexOf(',', start);
    String tok = (comma >= 0) ? line.substring(start, comma) : line.substring(start);
    out[c] = tok.toFloat();
    if (comma < 0 && c < kNumFeatures - 1) return false;
    start = comma + 1;
  }
  return true;
}

static void generate_sim_sample(int step, float out[kNumFeatures]) {
  const float t = step * 0.1f;
  const float omega = 2.0f * PI * 1.45f;
  float vx = 0.55f * sinf(omega * t) + 0.22f * sinf(2.0f * omega * t);
  float vy = 0.50f * cosf(omega * t) + 0.20f * cosf(2.0f * omega * t);
  float temp = 44.0f + 1.2f * sinf(2.0f * PI * t / 120.0f);
  int phase = step % 240;
  if (phase >= 100 && phase < 160) {
    if (phase % 7 == 0) { vx += 1.35f; vy += 1.10f; }
    temp += 5.2f * ((phase - 100) / 60.0f);
  }
  out[0] = vx; out[1] = vy; out[2] = temp;
}

static void push_sample(const float raw[kNumFeatures]) {
  for (int c = 0; c < kNumFeatures; ++c) {
    float span = kFeatMax[c] - kFeatMin[c];
    if (span < 1e-6f) span = 1e-6f;
    g_ring_buf[g_write_idx][c] = clampf((raw[c] - kFeatMin[c]) / span, 0.0f, 1.0f);
  }
  g_write_idx = (g_write_idx + 1) % kWindowSize;
  g_samples_seen++;
}

static void run_inference_window() {
  float norm_win[kWindowSize][kNumFeatures];
  const int total_elems = kWindowSize * kNumFeatures;
  for (int t = 0; t < kWindowSize; ++t) {
    int r_idx = (g_write_idx + t) % kWindowSize;
    for (int c = 0; c < kNumFeatures; ++c) {
      float v = g_ring_buf[r_idx][c];
      norm_win[t][c] = v;
      if (g_input->type == kTfLiteInt8) {
        g_input->data.int8[t * kNumFeatures + c] = quantize_int8(v, kInScale, kInZeroPoint);
      } else {
        g_input->data.f[t * kNumFeatures + c] = v;
      }
    }
  }

  int64_t t0 = esp_timer_get_time();
  TfLiteStatus status = g_interpreter->Invoke();
  int64_t t1 = esp_timer_get_time();
  if (status != kTfLiteOk) {
    Serial.println("{\"error\":\"invoke_failed\"}");
    return;
  }

  float mae_sum = 0.0f;
  for (int i = 0; i < total_elems; ++i) {
    int t = i / kNumFeatures, c = i % kNumFeatures;
    float recon = (g_output->type == kTfLiteInt8)
        ? dequantize_int8(g_output->data.int8[i], kOutScale, kOutZeroPoint)
        : g_output->data.f[i];
    mae_sum += fabsf(recon - norm_win[t][c]);
  }
  float mae = mae_sum / static_cast<float>(total_elems);
  int is_anom = (mae >= kThreshold) ? 1 : 0;
  float lat_ms = (t1 - t0) / 1000.0f;
  g_window_id++;
  Serial.printf(
      "{\"model\":\"%s\",\"window_id\":%u,\"latency_ms\":%.3f,\"mae\":%.5f,"
      "\"threshold\":%.5f,\"anomaly\":%d,\"arena_used_kb\":%.2f,"
      "\"free_internal_kb\":%.2f,\"free_psram_kb\":%.2f}\n",
      MODEL_NAME, g_window_id, lat_ms, mae, kThreshold, is_anom,
      g_interpreter->arena_used_bytes() / 1024.0f,
      heap_caps_get_free_size(MALLOC_CAP_INTERNAL) / 1024.0f,
      heap_caps_get_free_size(MALLOC_CAP_SPIRAM) / 1024.0f);
}

void setup() {
  Serial.begin(115200);
  delay(1200);
  Serial.printf("{\"event\":\"boot\",\"model\":\"%s\",\"arena_alloc_kb\":%d,\"tier\":\"%s\",\"psram\":%s}\n",
                MODEL_NAME, kArenaBytes / 1024, USE_PSRAM_ARENA ? "PSRAM" : "INTERNAL_SRAM",
                psramFound() ? "true" : "false");
  if (!init_tflite_micro()) {
    Serial.println("{\"event\":\"init_failed\"}");
    while (true) delay(1000);
  }
  Serial.printf("{\"event\":\"ready\",\"source\":\"%s\",\"model_bytes\":%u,\"arena_used_bytes\":%u,\"threshold\":%.5f}\n",
                g_loaded_from_spiffs ? "spiffs" : "flash_header",
                static_cast<unsigned int>(g_model_len),
                static_cast<unsigned int>(g_interpreter->arena_used_bytes()),
                kThreshold);
}

void loop() {
  float sample[kNumFeatures];
  bool got = parse_serial_sample(sample);
#if SENSOR_MODE_SIM
  if (!got) {
    generate_sim_sample(g_samples_seen, sample);
    got = true;
    delay(100);
  }
#endif
  if (got) {
    push_sample(sample);
    if (g_samples_seen >= kWindowSize) run_inference_window();
  }
}
