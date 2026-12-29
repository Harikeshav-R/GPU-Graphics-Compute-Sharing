// E01 stock baseline, OpenGL side: eight fragment-shader jobs on surfaceless NVIDIA EGL.
// identity.inc is the device-selection and GL identity prefix of ../preflight/egl.cpp.
#include "worker.hpp"

#include "identity.inc"

#include <chrono>

struct Worker {
    static constexpr uint32_t tag = 0x474c0001u;
    static constexpr unsigned elements = side * side;

    explicit Worker(const char *uuid) {
        const Uuid wanted = parseUuid(uuid);
        context = makeContext(selectDevice(wanted), display);
        requireNvidiaGl(wanted);

        GLint major = 0, minor = 0, timerBits = 0;
        glGetIntegerv(GL_MAJOR_VERSION, &major);
        glGetIntegerv(GL_MINOR_VERSION, &minor);
        glGetQueryiv(GL_TIMESTAMP, GL_QUERY_COUNTER_BITS, &timerBits);
        requireNoGlError("version and timer queries");
        if (major < 4 || (major == 4 && minor < 6)) fail("OpenGL 4.6 unavailable");
        if (timerBits == 0) fail("GL timestamps unavailable");

        buildProgram();

        glGenVertexArrays(1, &vertexArray);
        glBindVertexArray(vertexArray);
        glGenRenderbuffers(slots, targets);
        glGenFramebuffers(slots, framebuffers);
        for (unsigned k = 0; k < slots; ++k) {
            glBindRenderbuffer(GL_RENDERBUFFER, targets[k]);
            glRenderbufferStorage(GL_RENDERBUFFER, GL_R32UI, side, side);
            glBindFramebuffer(GL_FRAMEBUFFER, framebuffers[k]);
            glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, targets[k]);
            if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) fail("framebuffer incomplete");
        }
        glViewport(0, 0, side, side); // a surfaceless context starts with an empty viewport
        glDisable(GL_BLEND);
        glDisable(GL_DITHER);
        glDisable(GL_FRAMEBUFFER_SRGB);
        glGenQueries(2, timestamps);
        requireNoGlError("GL worker setup");
    }

    Worker(const Worker &) = delete;
    Worker &operator=(const Worker &) = delete;

    // GPU nanoseconds from before the first draw to after the last one.
    uint64_t run(uint32_t first, uint32_t rounds, bool shortMode) {
        // Long mode splits each target into 128 two-row draws; every row is covered once.
        constexpr unsigned stripHeight = 2;
        static_assert(side % stripHeight == 0);

        if (shortMode)
            glDisable(GL_SCISSOR_TEST);
        else
            glEnable(GL_SCISSOR_TEST);
        glUniform1ui(roundsLocation, rounds);

        glQueryCounter(timestamps[0], GL_TIMESTAMP);
        for (unsigned k = 0; k < slots; ++k) {
            glBindFramebuffer(GL_FRAMEBUFFER, framebuffers[k]);
            glUniform1ui(seedLocation, ((first + k) * 0x9e3779b9u) ^ tag);
            if (shortMode) {
                glDrawArrays(GL_TRIANGLES, 0, 3);
            } else {
                for (unsigned y = 0; y < side; y += stripHeight) {
                    glScissor(0, y, side, stripHeight);
                    glDrawArrays(GL_TRIANGLES, 0, 3);
                }
            }
        }
        glQueryCounter(timestamps[1], GL_TIMESTAMP);
        const GLsync fence = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
        if (!fence) fail("glFenceSync");
        glFlush();
        requireNoGlError("draw submission");

        constexpr std::chrono::seconds limit{10};
        const auto deadline = std::chrono::steady_clock::now() + limit;
        const GLenum waited = glClientWaitSync(fence, 0, std::chrono::nanoseconds(limit).count());
        if (waited == GL_TIMEOUT_EXPIRED) fail("GL fence timed out");
        if (waited != GL_ALREADY_SIGNALED && waited != GL_CONDITION_SATISFIED) fail("glClientWaitSync");
        glDeleteSync(fence);

        // GL_QUERY_RESULT blocks without a bound, so first require availability.
        for (GLint available = 0; !available;) {
            glGetQueryObjectiv(timestamps[1], GL_QUERY_RESULT_AVAILABLE, &available);
            requireNoGlError("timestamp availability");
            if (!available && std::chrono::steady_clock::now() > deadline) fail("GL timestamp timed out");
        }
        GLuint64 begin = 0, end = 0;
        glGetQueryObjectui64v(timestamps[0], GL_QUERY_RESULT, &begin);
        glGetQueryObjectui64v(timestamps[1], GL_QUERY_RESULT, &end);
        requireNoGlError("timestamp results");
        if (end <= begin) fail("GL timestamps did not advance");
        return end - begin;
    }

    // Rows are bottom up, so host[y * side + x] is the fragment at gl_FragCoord (x, y).
    void read(unsigned slot, uint32_t *host) {
        glBindFramebuffer(GL_READ_FRAMEBUFFER, framebuffers[slot]);
        glReadPixels(0, 0, side, side, GL_RED_INTEGER, GL_UNSIGNED_INT, host);
        requireNoGlError("glReadPixels");
    }

    ~Worker() {
        glDeleteQueries(2, timestamps);
        glDeleteFramebuffers(slots, framebuffers);
        glDeleteRenderbuffers(slots, targets);
        glDeleteVertexArrays(1, &vertexArray);
        glDeleteProgram(program);
        requireNoGlError("GL worker teardown");
        requireEgl(eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT) &&
                       eglDestroyContext(display, context) && eglTerminate(display),
                   "EGL teardown");
    }

private:
    static GLuint compile(GLenum type, const char *source) {
        const GLuint shader = glCreateShader(type);
        glShaderSource(shader, 1, &source, nullptr);
        glCompileShader(shader);
        GLint ok = GL_FALSE;
        glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
        if (!ok) {
            char log[4096] = {};
            glGetShaderInfoLog(shader, sizeof log, nullptr, log);
            std::fprintf(stderr, "%s\n", log);
            fail("shader compilation");
        }
        return shader;
    }

    void buildProgram() {
        const GLuint vertex = compile(GL_VERTEX_SHADER, R"(#version 460
void main() { // one triangle covering the viewport
    gl_Position = vec4(vec2((gl_VertexID << 1) & 2, gl_VertexID & 2) * 2.0 - 1.0, 0.0, 1.0);
}
)");
        const GLuint fragment = compile(GL_FRAGMENT_SHADER, R"(#version 460
uniform uint side;
uniform uint seed; // (frame * 0x9e3779b9) ^ tag, modulo 2^32
uniform uint rounds;
layout(location = 0) out uint result;
void main() {
    uint x = (uint(gl_FragCoord.y) * side + uint(gl_FragCoord.x)) ^ seed;
    for (uint j = 0u; j < rounds; ++j) x = x * 1664525u + 1013904223u;
    result = x;
}
)");
        program = glCreateProgram();
        glAttachShader(program, vertex);
        glAttachShader(program, fragment);
        glLinkProgram(program);
        GLint ok = GL_FALSE;
        glGetProgramiv(program, GL_LINK_STATUS, &ok);
        if (!ok) {
            char log[4096] = {};
            glGetProgramInfoLog(program, sizeof log, nullptr, log);
            std::fprintf(stderr, "%s\n", log);
            fail("program link");
        }
        glDeleteShader(vertex);
        glDeleteShader(fragment);
        glUseProgram(program);
        const GLint sideLocation = glGetUniformLocation(program, "side");
        seedLocation = glGetUniformLocation(program, "seed");
        roundsLocation = glGetUniformLocation(program, "rounds");
        if (sideLocation < 0 || seedLocation < 0 || roundsLocation < 0) fail("missing shader uniform");
        glUniform1ui(sideLocation, side);
        requireNoGlError("program setup");
    }

    EGLDisplay display = EGL_NO_DISPLAY;
    EGLContext context = EGL_NO_CONTEXT;
    GLuint program = 0, vertexArray = 0;
    GLuint targets[slots] = {}, framebuffers[slots] = {}, timestamps[2] = {};
    GLint seedLocation = -1, roundsLocation = -1;
};

int main(int argc, char **argv) { return serve<Worker>(argc, argv); }
