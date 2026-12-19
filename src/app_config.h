// Text shown for each class. PlatformIO defines APP_SINK or APP_FACE for each
// environment (see platformio.ini).
//
// The order has to match the class order used in training, which Keras takes
// from the alphabetical order of the dataset folders.

#pragma once

struct ClassLabel {
    const char *line1;
    const char *line2;  // optional second line on the OLED
};

#if defined(APP_SINK)
static const ClassLabel kLabels[] = {
    {"Sink clean!", nullptr},
    {"Few items", nullptr},
    {"More items", nullptr},
    {"Sink full", nullptr},
    {"CLEAN IT", "NOW!"},
};
#elif defined(APP_FACE)
static const ClassLabel kLabels[] = {
    {"Roommate 1", nullptr},
    {"Roommate 2", nullptr},
    {"Roommate 3", nullptr},
    {"Shishir", nullptr},
    {"Roommate 4", nullptr},
};
#else
#error "Define APP_SINK or APP_FACE (pio run -e sink / -e face)"
#endif

static const int kNumClasses = sizeof(kLabels) / sizeof(kLabels[0]);
