// The sources mark what they export the way Windows wants it. Included before them on other systems.
#pragma once
#define __declspec(x) __attribute__((visibility("default")))
#define _fseeki64 fseeko64
