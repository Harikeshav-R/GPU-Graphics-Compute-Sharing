// E13r probe: interface between guard.cpp (selection gates) and render.cpp (the draw).
#pragma once

// Call only after every selection gate in guard.cpp has passed. uuid is the 16-byte CUDA device
// UUID; render_major/minor name its DRM render node. Returns 0 on pass. Writes its own flushed
// "render.<key>=<value>" lines to stdout.
int render_zink(const unsigned char *uuid, unsigned int render_major, unsigned int render_minor);
