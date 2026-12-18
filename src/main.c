#include <stdio.h>
#include "xdna_ng.h"

int main() {
    xdna_dev dev;
    return xdna_open(&dev, NULL);
}