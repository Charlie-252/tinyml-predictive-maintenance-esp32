#include <Arduino.h>
#include <Chirale_TensorFlowLite.h>
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "feature_scaler.h"
#include "golden_vectors.h"
#include "mlp_int8_model.h"

namespace DTModel {
  #include "decision_tree_model.h"
  Eloquent::ML::Port::DecisionTree clf;
}

namespace RFModel {
  #include "random_forest_compact.h"
  Eloquent::ML::Port::RandomForest clf;
}

constexpr int kTensorArenaSize = 8 * 1024;
alignas(16) uint8_t tensor_arena[kTensorArenaSize];

const tflite::Model* tfl_model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* tfl_input = nullptr;
TfLiteTensor* tfl_output = nullptr;

void setup() {
  Serial.begin(115200);
  while (!Serial) { delay(10); }
  delay(500);

  Serial.println("==================================================================");
  Serial.println("  TinyML Predictive Maintenance Benchmark on ESP32 (TFLite Micro) ");
  Serial.println("==================================================================");
  Serial.printf("Initial Free Heap SRAM: %u bytes\n", ESP.getFreeHeap());

  // Initialize native TensorFlow Lite Micro Interpreter
  tfl_model = tflite::GetModel(mlp_int8_model);
  static tflite::AllOpsResolver resolver;
  static tflite::MicroInterpreter static_interpreter(
      tfl_model, resolver, tensor_arena, kTensorArenaSize);
  interpreter = &static_interpreter;

  if (interpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("ERROR: AllocateTensors() failed!");
    while (true) { delay(1000); }
  }

  tfl_input = interpreter->input(0);
  tfl_output = interpreter->output(0);
  Serial.printf("TFLM Arena Used: %u / %d bytes | Free Heap: %u bytes\n\n",
                interpreter->arena_used_bytes(), kTensorArenaSize, ESP.getFreeHeap());

  int dt_matches = 0, rf_matches = 0, mlp_matches = 0;
  unsigned long dt_total_us = 0, rf_total_us = 0, mlp_total_us = 0;

  Serial.println("ID | True | DT(C/Py) | RF(C/Py) | MLP_Prob(C / Py)  | dt_us | rf_us | mlp_us");
  Serial.println("------------------------------------------------------------------------------");

  for (int i = 0; i < NUM_TEST_VECTORS; i++) {
    float scaled_x[NUM_FEATURES];
    for (int f = 0; f < NUM_FEATURES; f++) {
      scaled_x[f] = (TEST_FEATURES[i][f] - FEATURE_MEANS[f]) / FEATURE_STDS[f];
    }

    // 1. Decision Tree (Pure C)
    unsigned long t0 = micros();
    int dt_pred = DTModel::clf.predict(scaled_x);
    unsigned long dt_us = micros() - t0;
    dt_total_us += dt_us;
    if (dt_pred == PY_DT_PREDS[i]) dt_matches++;

    // 2. Compact Random Forest (15 Trees, Pure C)
    t0 = micros();
    int rf_pred = RFModel::clf.predict(scaled_x);
    unsigned long rf_us = micros() - t0;
    rf_total_us += rf_us;
    if (rf_pred == PY_RF_PREDS[i]) rf_matches++;

    // 3. Native INT8 MLP (TensorFlow Lite Micro)
    t0 = micros();
    for (int f = 0; f < NUM_FEATURES; f++) {
      float q_val = roundf(scaled_x[f] / MLP_INT8_IN_SCALE) + MLP_INT8_IN_ZERO;
      if (q_val < -128.0f) q_val = -128.0f;
      if (q_val > 127.0f)  q_val = 127.0f;
      tfl_input->data.int8[f] = (int8_t)q_val;
    }
    interpreter->Invoke();
    int8_t raw_out = tfl_output->data.int8[0];
    float mlp_prob = ((int)raw_out - MLP_INT8_OUT_ZERO) * MLP_INT8_OUT_SCALE;
    unsigned long mlp_us = micros() - t0;
    mlp_total_us += mlp_us;

    int mlp_pred = (mlp_prob >= MLP_OPT_THRESHOLD) ? 1 : 0;
    int py_mlp_pred = (PY_MLP_PROBS[i] >= MLP_OPT_THRESHOLD) ? 1 : 0;
    if (mlp_pred == py_mlp_pred) mlp_matches++;

    Serial.printf("%2d |  %d   |   %d / %d  |   %d / %d  |  %.4f / %.4f | %5lu | %5lu | %6lu\n",
                  i + 1, TRUE_LABELS[i],
                  dt_pred, PY_DT_PREDS[i],
                  rf_pred, PY_RF_PREDS[i],
                  mlp_prob, PY_MLP_PROBS[i],
                  dt_us, rf_us, mlp_us);
  }

  Serial.println("\n==================== SUMMARY REPORT ====================");
  Serial.printf("Decision Tree Parity : %d/%d | Avg Latency: %.2f us\n",
                dt_matches, NUM_TEST_VECTORS, (float)dt_total_us / NUM_TEST_VECTORS);
  Serial.printf("Compact RF Parity    : %d/%d | Avg Latency: %.2f us\n",
                rf_matches, NUM_TEST_VECTORS, (float)rf_total_us / NUM_TEST_VECTORS);
  Serial.printf("INT8 MLP (TFLM) Par. : %d/%d | Avg Latency: %.2f us\n",
                mlp_matches, NUM_TEST_VECTORS, (float)mlp_total_us / NUM_TEST_VECTORS);
  Serial.println("========================================================");
}

void loop() { delay(5000); }
