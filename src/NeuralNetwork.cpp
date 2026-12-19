#include "NeuralNetwork.h"

#include <Arduino.h>

#if defined(APP_SINK)
#include "../models/sink/model.cc"
#elif defined(APP_FACE)
#include "../models/face/model.cc"
#endif

// Allocated in PSRAM; the MobileNetV2 face model does not fit in internal RAM.
static const int kTensorArenaSize = 3 * 1024 * 1024;

NeuralNetwork::NeuralNetwork()
{
    model = tflite::GetModel(gmodel);
    if (model->version() != TFLITE_SCHEMA_VERSION) {
        MicroPrintf("Model schema version %d, expected %d",
                    model->version(), TFLITE_SCHEMA_VERSION);
        return;
    }

    tensor_arena = (uint8_t *)heap_caps_malloc(
        kTensorArenaSize, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (tensor_arena == nullptr) {
        MicroPrintf("Could not allocate %d bytes of PSRAM", kTensorArenaSize);
        return;
    }

    static tflite::AllOpsResolver resolver;
    static tflite::MicroInterpreter static_interpreter(
        model, resolver, tensor_arena, kTensorArenaSize);
    interpreter = &static_interpreter;

    if (interpreter->AllocateTensors() != kTfLiteOk) {
        MicroPrintf("AllocateTensors() failed");
        return;
    }
    MicroPrintf("Tensor arena: %d of %d bytes used",
                interpreter->arena_used_bytes(), kTensorArenaSize);

    // main.cpp reads and writes these tensors as uint8.
    if (interpreter->input(0)->type != kTfLiteUInt8 ||
        interpreter->output(0)->type != kTfLiteUInt8) {
        MicroPrintf("Expected a model with uint8 input and output");
        return;
    }
    input = interpreter->input(0);
    output = interpreter->output(0);
}
