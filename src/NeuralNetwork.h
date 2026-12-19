// Thin wrapper around the TensorFlow Lite Micro interpreter.

#pragma once

#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_log.h"
#include "tensorflow/lite/schema/schema_generated.h"

class NeuralNetwork {
public:
    NeuralNetwork();

    // False if the model could not be loaded or did not fit in the arena.
    bool ready() const { return input != nullptr && output != nullptr; }

    TfLiteTensor *getInput() { return input; }
    TfLiteTensor *getOutput() { return output; }
    TfLiteStatus predict() { return interpreter->Invoke(); }

private:
    const tflite::Model *model = nullptr;
    tflite::MicroInterpreter *interpreter = nullptr;
    TfLiteTensor *input = nullptr;
    TfLiteTensor *output = nullptr;
    uint8_t *tensor_arena = nullptr;
};
