#include <stdio.h>
#include "xdna_ng.h"

int main() {
    xdna_dev dev;
    xdna_open(&dev, NULL);
    xdna_close(&dev);
    return 0;
}