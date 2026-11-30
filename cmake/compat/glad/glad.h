#pragma once

// Arch's libigl headers include glad 1's header, while this project already
// depends on GLEW. Provide the small glad 1 loader interface libigl's GLFW
// viewer calls and let GLEW resolve the OpenGL entry points.
#include <GL/glew.h>

using GLADloadproc = void *(*)(const char *name);

inline int gladLoadGLLoader(GLADloadproc load) {
    (void)load;
    return glewInit() == GLEW_OK;
}
