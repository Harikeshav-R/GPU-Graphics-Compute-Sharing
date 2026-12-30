// See gl.hpp. Device selection follows ../preflight/egl.cpp; no identifier is ever printed.
#include "gl.hpp"

#define EGL_NO_X11
#define MESA_EGL_NO_X11_HEADERS
#define GL_GLEXT_PROTOTYPES
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GL/glcorearb.h>
#include <cuda.h>

#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace bridge {
namespace {

// GL_EXT_memory_object, declared here so the header version does not matter.
constexpr GLenum kNumDeviceUuids = 0x9596;  // GL_NUM_DEVICE_UUIDS_EXT
constexpr GLenum kDeviceUuid = 0x9597;      // GL_DEVICE_UUID_EXT
using GetUnsignedByteIndexed = void (*)(GLenum, GLuint, GLubyte*);

constexpr GLuint kPoison = 0xA5A5A5A5u;  // as oracle.hpp
constexpr GLuint64 kTimeoutNs = 2'000'000'000;
constexpr size_t kUuidSize = 16;

// The triangle and recurrence of the E07 base shaders (../queue/quad.vert, chain.frag).
constexpr const char* kVertexSource = R"(#version 430
void main() {
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
)";

constexpr const char* kFragmentSource = R"(#version 430
layout(location = 0) uniform uint seed;
layout(location = 1) uniform uint rounds;
layout(std430, binding = 0) writeonly buffer Result {
    uint value;
} result;
void main() {
    uint x = seed;
    for (uint i = 0u; i < rounds; ++i) {
        x ^= x >> 16;
        x = x * 1664525u + 1013904223u;
    }
    result.value = x;
}
)";

struct State {
    EGLDisplay display = EGL_NO_DISPLAY;
    EGLContext context = EGL_NO_CONTEXT;
    GLuint program = 0, vertex_array = 0, renderbuffer = 0, framebuffer = 0, buffer = 0;
    GLsync fence = nullptr;
} s;

void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(std::string("bridge gl: ") + what);
}

void require_no_gl_error(const char* stage) {
    const GLenum error = glGetError();
    if (error != GL_NO_ERROR)
        throw std::runtime_error(std::string("bridge gl: ") + stage + ": GL error " +
                                 std::to_string(error));
}

template <typename F>
F proc(const char* name) {
    const F function = reinterpret_cast<F>(eglGetProcAddress(name));
    require(function != nullptr, name);
    return function;
}

bool has_extension(const char* list, const char* name) {
    const size_t length = std::strlen(name);
    for (const char* p = list; p && (p = std::strstr(p, name)); p += length)
        if ((p == list || p[-1] == ' ') && (p[length] == ' ' || p[length] == '\0')) return true;
    return false;
}

// The unique EGL device with this UUID: EGL_DEVICE_UUID_EXT where the device reports it,
// otherwise the CUDA device behind EGL_CUDA_DEVICE_NV. EGL order says nothing about CUDA's.
EGLDeviceEXT select_device(const unsigned char* wanted) {
    const char* client = eglQueryString(EGL_NO_DISPLAY, EGL_EXTENSIONS);
    require(has_extension(client, "EGL_EXT_platform_device"), "EGL_EXT_platform_device missing");
    require(has_extension(client, "EGL_EXT_device_base") ||
                (has_extension(client, "EGL_EXT_device_enumeration") &&
                 has_extension(client, "EGL_EXT_device_query")),
            "EGL device enumeration/query extensions missing");
    const auto query_devices = proc<PFNEGLQUERYDEVICESEXTPROC>("eglQueryDevicesEXT");
    const auto query_string = proc<PFNEGLQUERYDEVICESTRINGEXTPROC>("eglQueryDeviceStringEXT");

    EGLint count = 0;
    require(query_devices(0, nullptr, &count) && count > 0, "no EGL devices");
    std::vector<EGLDeviceEXT> devices(count);
    require(query_devices(count, devices.data(), &count), "eglQueryDevicesEXT");

    EGLDeviceEXT selected = EGL_NO_DEVICE_EXT;
    int matches = 0;
    for (EGLint i = 0; i < count; ++i) {
        const char* extensions = query_string(devices[i], EGL_EXTENSIONS);
        require(extensions != nullptr, "eglQueryDeviceStringEXT");
        bool match = false;
        if (has_extension(extensions, "EGL_EXT_device_persistent_id")) {
            const auto query_binary =
                proc<PFNEGLQUERYDEVICEBINARYEXTPROC>("eglQueryDeviceBinaryEXT");
            unsigned char uuid[kUuidSize] = {};
            EGLint size = 0;
            require(query_binary(devices[i], EGL_DEVICE_UUID_EXT, kUuidSize, uuid, &size) &&
                        size == static_cast<EGLint>(kUuidSize),
                    "EGL_DEVICE_UUID_EXT query");
            match = std::memcmp(uuid, wanted, kUuidSize) == 0;
        } else if (has_extension(extensions, "EGL_NV_device_cuda")) {
            const auto query_attrib =
                proc<PFNEGLQUERYDEVICEATTRIBEXTPROC>("eglQueryDeviceAttribEXT");
            EGLAttrib handle = -1;  // a CUdevice; the query fails for devices CUDA cannot see
            CUuuid uuid{};
            match = query_attrib(devices[i], EGL_CUDA_DEVICE_NV, &handle) &&
                    cuDeviceGetUuid(&uuid, static_cast<CUdevice>(handle)) == CUDA_SUCCESS &&
                    std::memcmp(uuid.bytes, wanted, kUuidSize) == 0;
        }
        if (match) {
            selected = devices[i];
            ++matches;
        }
    }
    require(matches == 1, "exactly one EGL device with the CUDA device UUID");
    return selected;
}

// Surfaceless compatibility context, as preflight and E01.
void make_context(EGLDeviceEXT device) {
    const auto get_display = proc<PFNEGLGETPLATFORMDISPLAYEXTPROC>("eglGetPlatformDisplayEXT");
    s.display = get_display(EGL_PLATFORM_DEVICE_EXT, device, nullptr);
    require(s.display != EGL_NO_DISPLAY, "eglGetPlatformDisplayEXT");
    EGLint major = 0, minor = 0;
    require(eglInitialize(s.display, &major, &minor), "eglInitialize");

    const auto query_display = proc<PFNEGLQUERYDISPLAYATTRIBEXTPROC>("eglQueryDisplayAttribEXT");
    EGLAttrib bound = 0;
    require(query_display(s.display, EGL_DEVICE_EXT, &bound) &&
                reinterpret_cast<EGLDeviceEXT>(bound) == device,
            "initialized display is bound to the selected device");
    require(major > 1 || (major == 1 && minor >= 5) ||
                has_extension(eglQueryString(s.display, EGL_EXTENSIONS),
                              "EGL_KHR_surfaceless_context"),
            "EGL_KHR_surfaceless_context missing");
    require(eglBindAPI(EGL_OPENGL_API), "eglBindAPI");
    const EGLint attributes[] = {EGL_SURFACE_TYPE, EGL_PBUFFER_BIT, EGL_RENDERABLE_TYPE,
                                 EGL_OPENGL_BIT,   EGL_RED_SIZE,    8,
                                 EGL_GREEN_SIZE,   8,               EGL_BLUE_SIZE,
                                 8,                EGL_ALPHA_SIZE,  8,
                                 EGL_NONE};
    EGLConfig config = nullptr;
    EGLint configs = 0;
    require(eglChooseConfig(s.display, attributes, &config, 1, &configs) && configs == 1,
            "eglChooseConfig");
    s.context = eglCreateContext(s.display, config, EGL_NO_CONTEXT, nullptr);
    require(s.context != EGL_NO_CONTEXT, "eglCreateContext");
    require(eglMakeCurrent(s.display, EGL_NO_SURFACE, EGL_NO_SURFACE, s.context),
            "surfaceless eglMakeCurrent");
}

// The live context must itself report exactly this device; there is no fallback.
void require_context_device(const unsigned char* wanted) {
    const auto* vendor = reinterpret_cast<const char*>(glGetString(GL_VENDOR));
    const auto* renderer = reinterpret_cast<const char*>(glGetString(GL_RENDERER));
    const auto* version = reinterpret_cast<const char*>(glGetString(GL_VERSION));
    require_no_gl_error("glGetString");
    require(vendor && renderer && version, "GL strings");
    require(std::strcmp(vendor, "NVIDIA Corporation") == 0, "GL vendor is NVIDIA");
    GLint major = 0, minor = 0, extension_count = 0;
    glGetIntegerv(GL_MAJOR_VERSION, &major);
    glGetIntegerv(GL_MINOR_VERSION, &minor);
    require(major > 4 || (major == 4 && minor >= 3), "OpenGL 4.3");

    bool memory_object = false;
    glGetIntegerv(GL_NUM_EXTENSIONS, &extension_count);
    for (GLint i = 0; i < extension_count && !memory_object; ++i)
        memory_object = std::strcmp(reinterpret_cast<const char*>(glGetStringi(GL_EXTENSIONS, i)),
                                    "GL_EXT_memory_object") == 0;
    require(memory_object, "GL_EXT_memory_object, needed for the context UUID");
    GLint devices = 0;
    glGetIntegerv(kNumDeviceUuids, &devices);
    require(devices == 1, "one device for the GL context");
    GLubyte uuid[kUuidSize] = {};
    proc<GetUnsignedByteIndexed>("glGetUnsignedBytei_vEXT")(kDeviceUuid, 0, uuid);
    require_no_gl_error("GL_DEVICE_UUID_EXT");
    require(std::memcmp(uuid, wanted, kUuidSize) == 0, "GL context UUID equals CUDA");

    std::fprintf(stderr, "bridge: egl_uuid_match=1 gl_uuid_match=1\n");
    std::fprintf(stderr, "bridge: gl_vendor=\"%s\" gl_renderer=\"%s\" gl_version=\"%s\"\n", vendor,
                 renderer, version);
}

GLuint compile(GLenum type, const char* source) {
    const GLuint shader = glCreateShader(type);
    glShaderSource(shader, 1, &source, nullptr);
    glCompileShader(shader);
    GLint ok = GL_FALSE;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[2048] = {};
        glGetShaderInfoLog(shader, sizeof(log), nullptr, log);
        throw std::runtime_error(std::string("bridge gl: shader compilation: ") + log);
    }
    return shader;
}

void build_program() {
    const GLuint vertex = compile(GL_VERTEX_SHADER, kVertexSource);
    const GLuint fragment = compile(GL_FRAGMENT_SHADER, kFragmentSource);
    s.program = glCreateProgram();
    glAttachShader(s.program, vertex);
    glAttachShader(s.program, fragment);
    glLinkProgram(s.program);
    glDeleteShader(vertex);
    glDeleteShader(fragment);
    GLint ok = GL_FALSE;
    glGetProgramiv(s.program, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[2048] = {};
        glGetProgramInfoLog(s.program, sizeof(log), nullptr, log);
        throw std::runtime_error(std::string("bridge gl: program link: ") + log);
    }
}

void insert_fence() {
    s.fence = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    require(s.fence != nullptr, "glFenceSync");
    glFlush();
}

}  // namespace

void init_gl(const unsigned char* cuda_uuid) {
    make_context(select_device(cuda_uuid));
    require_context_device(cuda_uuid);
    build_program();

    // All state stays bound: this context does nothing else.
    glUseProgram(s.program);
    glGenVertexArrays(1, &s.vertex_array);
    glBindVertexArray(s.vertex_array);
    glGenRenderbuffers(1, &s.renderbuffer);
    glBindRenderbuffer(GL_RENDERBUFFER, s.renderbuffer);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, 1, 1);
    glGenFramebuffers(1, &s.framebuffer);
    glBindFramebuffer(GL_FRAMEBUFFER, s.framebuffer);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER,
                              s.renderbuffer);
    require(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE,
            "framebuffer complete");
    glViewport(0, 0, 1, 1);  // a surfaceless context starts with an empty viewport
    glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);  // the SSBO is the only output
    glGenBuffers(1, &s.buffer);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, s.buffer);  // stays bound for upload and readback
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof(GLuint), &kPoison, GL_DYNAMIC_READ);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, s.buffer);
    require_no_gl_error("setup");
}

void prepare_gl(uint32_t seed, uint32_t rounds) {
    glUniform1ui(0, seed);
    glUniform1ui(1, rounds);
    glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(GLuint), &kPoison);
    insert_fence();  // the poison upload must not fall inside the timed interval
    wait_gl();
    require_no_gl_error("prepare");
}

void submit_gl() {
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);  // for read_gl's glGetBufferSubData
    insert_fence();
}

void wait_gl() {
    const GLenum waited = glClientWaitSync(s.fence, 0, kTimeoutNs);
    require(waited != GL_TIMEOUT_EXPIRED, "fence timed out");
    require(waited == GL_ALREADY_SIGNALED || waited == GL_CONDITION_SATISFIED, "glClientWaitSync");
    glDeleteSync(s.fence);
    s.fence = nullptr;
}

uint32_t read_gl() {
    GLuint value = kPoison;
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(value), &value);
    require_no_gl_error("draw and readback");  // errors are sticky: covers submit and wait
    return value;
}

void destroy_gl() {
    glDeleteBuffers(1, &s.buffer);
    glDeleteFramebuffers(1, &s.framebuffer);
    glDeleteRenderbuffers(1, &s.renderbuffer);
    glDeleteVertexArrays(1, &s.vertex_array);
    glDeleteProgram(s.program);
    require_no_gl_error("teardown");
    require(eglMakeCurrent(s.display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT) &&
                eglDestroyContext(s.display, s.context) && eglTerminate(s.display),
            "EGL teardown");
    s = State{};
}

}  // namespace bridge
