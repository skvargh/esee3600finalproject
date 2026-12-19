// Sink Secretary: classify camera frames on an ESP32-S3 and show the result on
// an OLED. Built once per model, see platformio.ini and app_config.h.
//
// Based on the VWW person detection example,
// (C) 2023 Heechul Yun <heechul.yun@ku.edu>, licensed under the MIT License.

#include <Arduino.h>
#include <U8g2lib.h>
#include <Wire.h>

#include "esp_camera.h"
#include "esp_timer.h"
#include "soc/rtc_cntl_reg.h"
#include "soc/soc.h"

#define CAMERA_MODEL_XIAO_ESP32S3
#include "camera_pins.h"

#include "NeuralNetwork.h"
#include "app_config.h"

static const int kInputWidth = 96;
static const int kInputHeight = 96;
static const int kDisplayMs = 2000;

// 128x64 SSD1306 on the XIAO expansion board (SDA = GPIO5, SCL = GPIO6)
U8G2_SSD1306_128X64_NONAME_F_HW_I2C u8g2(U8G2_R0, /* reset=*/ U8X8_PIN_NONE, /* clock=*/ 6, /* data=*/ 5);

static NeuralNetwork *g_nn = nullptr;

static uint32_t rgb565torgb888(uint16_t color)
{
    uint8_t lb = (color >> 8) & 0xFF;
    uint8_t hb = color & 0xFF;

    uint32_t r = (lb & 0x1F) << 3;
    uint32_t g = ((hb & 0x07) << 5) | ((lb & 0xE0) >> 3);
    uint32_t b = (hb & 0xF8);

    return (r << 16) | (g << 8) | b;
}

// Copy an RGB565 camera frame into the model's input tensor. The models were
// converted with uint8 input and output, so pixels go in as raw 0-255 bytes.
static void loadFrame(const camera_fb_t *fb, TfLiteTensor *input)
{
    assert(fb->format == PIXFORMAT_RGB565);

    const uint16_t *pixels = (const uint16_t *)fb->buf;
    const int startx = (fb->width - kInputWidth) / 2;
    const int starty = fb->height - kInputHeight;
    uint8_t *dst = input->data.uint8;

    for (int y = 0; y < kInputHeight; y++) {
        for (int x = 0; x < kInputWidth; x++) {
            uint32_t rgb = rgb565torgb888(pixels[(starty + y) * fb->width + startx + x]);
            *dst++ = (rgb >> 16) & 0xFF;
            *dst++ = (rgb >> 8) & 0xFF;
            *dst++ = rgb & 0xFF;
        }
    }
}

static int argmax(const TfLiteTensor *output)
{
    const uint8_t *scores = output->data.uint8;
    int best = 0;
    for (int i = 1; i < kNumClasses; i++) {
        if (scores[i] > scores[best]) best = i;
    }
    return best;
}

static void showLabel(const ClassLabel &label)
{
    u8g2.clearBuffer();
    u8g2.setFont(u8g2_font_ncenB14_tr);
    u8g2.drawStr(0, 24, label.line1);
    if (label.line2) u8g2.drawStr(0, 40, label.line2);
    u8g2.sendBuffer();
}

static esp_err_t initCamera()
{
    camera_config_t config = {};
    config.ledc_channel = LEDC_CHANNEL_0;
    config.ledc_timer = LEDC_TIMER_0;
    config.pin_d0 = Y2_GPIO_NUM;
    config.pin_d1 = Y3_GPIO_NUM;
    config.pin_d2 = Y4_GPIO_NUM;
    config.pin_d3 = Y5_GPIO_NUM;
    config.pin_d4 = Y6_GPIO_NUM;
    config.pin_d5 = Y7_GPIO_NUM;
    config.pin_d6 = Y8_GPIO_NUM;
    config.pin_d7 = Y9_GPIO_NUM;
    config.pin_xclk = XCLK_GPIO_NUM;
    config.pin_pclk = PCLK_GPIO_NUM;
    config.pin_vsync = VSYNC_GPIO_NUM;
    config.pin_href = HREF_GPIO_NUM;
    config.pin_sccb_sda = SIOD_GPIO_NUM;
    config.pin_sccb_scl = SIOC_GPIO_NUM;
    config.pin_pwdn = PWDN_GPIO_NUM;
    config.pin_reset = RESET_GPIO_NUM;
    config.xclk_freq_hz = 20000000;
    config.frame_size = FRAMESIZE_96X96;
    config.pixel_format = PIXFORMAT_RGB565;
    config.grab_mode = CAMERA_GRAB_WHEN_EMPTY;
    config.fb_location = CAMERA_FB_IN_PSRAM;
    config.jpeg_quality = 12;
    config.fb_count = 1;
    return esp_camera_init(&config);
}

void setup()
{
    WRITE_PERI_REG(RTC_CNTL_BROWN_OUT_REG, 0);  // disable brownout detector

    // Give the serial monitor a few seconds to attach, then start regardless.
    Serial.begin(115200);
    for (int i = 0; i < 6 && !Serial; i++) delay(1000);
    Serial.setDebugOutput(false);

    esp_err_t err = initCamera();
    if (err != ESP_OK) {
        Serial.printf("Camera init failed with error 0x%x\n", err);
        return;
    }

    g_nn = new NeuralNetwork();

    Wire1.begin(5, 6);
    u8g2.begin();
    u8g2.clearBuffer();
}

void loop()
{
    if (g_nn == nullptr || !g_nn->ready()) {
        delay(1000);
        return;
    }

    camera_fb_t *fb = esp_camera_fb_get();
    if (!fb) {
        Serial.println("Camera capture failed");
        return;
    }

    int64_t start = esp_timer_get_time();
    loadFrame(fb, g_nn->getInput());
    int64_t loaded = esp_timer_get_time();
    TfLiteStatus status = g_nn->predict();
    int64_t done = esp_timer_get_time();

    if (status != kTfLiteOk) {
        Serial.println("Inference failed");
        esp_camera_fb_return(fb);
        return;
    }

    const ClassLabel &label = kLabels[argmax(g_nn->getOutput())];
    Serial.printf("Preprocessing: %lld ms, Inference: %lld ms --> %s\n",
                  (loaded - start) / 1000, (done - loaded) / 1000, label.line1);
    showLabel(label);
    delay(kDisplayMs);

    // Returned last so the next frame is captured after the delay, not before.
    esp_camera_fb_return(fb);
}
