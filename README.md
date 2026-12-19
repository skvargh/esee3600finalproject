# Sink Secretary

Two small vision models on ESP32-S3 boards that work out how full the kitchen sink is and which roommate is standing at it. Everything runs on the device, with no cloud or phone involved, and the result shows up on a small OLED.

We built it for ESE 3600 (TinyML) at the University of Pennsylvania in Fall 2025, because our house shares one set of dishes and nobody was ever on the hook for the ones left in the sink.

![The five sink levels the model is trained on](docs/sink_levels.jpg)

## How it works

Each board runs the same firmware with a different model. It grabs a 96x96 frame from the camera, copies it into the model's input, runs it with TensorFlow Lite Micro, and shows the top class on the OLED.

| | Sink level | Roommate |
|---|---|---|
| Classes | 5 levels, clean to overflowing | 5 housemates |
| Architecture | 3-layer CNN trained from scratch | MobileNetV2 pretrained on ImageNet and frozen, with a new 128-unit classifier head |
| Parameters | 6.2 thousand | 2.4 million |
| Size after int8 quantization | 12.9 KB | 2.9 MB |
| Dataset | 108 photos we took of our sink | 441 photos and video frames of housemates |
| Validation accuracy | 100% (21 images) | 100% (88 images) |

We started with MobileNetV2 for the sink too, then switched to a small CNN that scored just as well on validation with a few hundred times fewer parameters.

Take the validation scores with a grain of salt. The sets are tiny, and they were split at random from the same photo sessions and videos, so near-identical images can land on both sides.

## Hardware

- 2x Seeed Studio XIAO ESP32S3 Sense (camera, 8 MB PSRAM)
- 2x XIAO expansion board with a 128x64 SSD1306 OLED

## Build and flash

You need [PlatformIO](https://platformio.org/install/cli).

```bash
pio run -e sink -t upload     # dish-level board
pio run -e face -t upload     # roommate board
pio device monitor            # predictions and inference time
```

## Layout

```
src/            firmware shared by both boards
  app_config.h  labels for each model
models/         quantized models, as .tflite and as the C arrays that get compiled in
lib/ESP_TF/     TensorFlow Lite Micro with ESP-NN kernels (vendored)
platformio.ini  one build target per board
```

## Known limitations

- **The sink model learned from the wrong kind of image.** We trained on 12 MP phone photos, and Keras shrinks images without antialiasing by default, which leaves sharp artifacts that a real 96x96 camera frame does not have. On ten of our own training photos, the model gets 10 right with the training resize and 2 with a smooth one. The fix is to retrain on frames from the device's camera.
- **Level 4 shows up as level 3.** The exported model has a separate weight scale for each output class, and this version of TensorFlow Lite Micro applies the first one to all of them. Re-exporting with a single scale for dense layers fixes it.
- **There is no "unknown" class.** The roommate model always picks one of the five people it was trained on, even for a guest or an empty kitchen.
- **The two models run on separate boards.** Linking them, so the display can say who left what, was the next step.
- The current firmware compiles for the ESP32-S3 and its inference code has been checked on a PC, but it has not been run on a board since the last round of fixes.

## Credits

Built by Shishir Vargheese and Luke McShane.

The firmware started from Heechul Yun's person detection example (MIT License). `lib/ESP_TF` contains TensorFlow Lite Micro and ESP-NN (Apache License 2.0) and KISS FFT (BSD).
