// E13r gate: application-owned headless desktop GL on Mesa EGL/Zink for one
// assigned render node. Identity is proven before anything is drawn; every
// failure returns nonzero and nothing is retried on another device or driver.
#include <EGL/egl.h>
#include <EGL/eglext.h>
#define GL_GLEXT_PROTOTYPES
#include <GL/glcorearb.h>

#include <sys/stat.h>
#include <sys/sysmacros.h>

#include <cstdio>
#include <cstring>

#include "probe.hpp"

namespace {

constexpr GLenum kNumDeviceUuids = 0x9596;  // GL_NUM_DEVICE_UUIDS_EXT
constexpr GLenum kDeviceUuid = 0x9597;      // GL_DEVICE_UUID_EXT
using GetUnsignedByteIndexed = void (*)(GLenum, GLuint, GLubyte *);

constexpr int kSize = 64;
constexpr GLuint64 kFenceTimeoutNs = 10'000'000'000;  // 10 s

struct Pixel {
  GLubyte c[4];
};
constexpr Pixel kClear{{17, 34, 51, 255}};
constexpr Pixel kTriangle{{204, 153, 102, 255}};

// Pixel coordinates, origin bottom-left. The triangle covers window-space
// (16,16) (48,16) (32,48), so both samples are far from every edge.
constexpr int kInside[2] = {32, 24};
constexpr int kOutside[2] = {4, 4};

constexpr const char *kVertexShader =
    "#version 330 core\n"
    "void main() {\n"
    "  const vec2 p[3] = vec2[3](vec2(-0.5, -0.5), vec2(0.5, -0.5), vec2(0.0, 0.5));\n"
    "  gl_Position = vec4(p[gl_VertexID], 0.0, 1.0);\n"
    "}\n";
constexpr const char *kFragmentShader =
    "#version 330 core\n"
    "out vec4 color;\n"
    "void main() { color = vec4(204.0, 153.0, 102.0, 255.0) / 255.0; }\n";

struct Egl {
  EGLDisplay display = EGL_NO_DISPLAY;
  EGLContext context = EGL_NO_CONTEXT;
};

void emit(const char *key, const char *value) {
  std::printf("render.%s=", key);
  for (const char *p = value; *p; ++p)
    std::putchar(*p >= 0x20 && *p < 0x7f ? *p : '?');
  std::putchar('\n');
  std::fflush(stdout);
}

void emit(const char *key, const Pixel &p) {
  char text[24];
  std::snprintf(text, sizeof text, "%d,%d,%d,%d", p.c[0], p.c[1], p.c[2], p.c[3]);
  emit(key, text);
}

bool matches(const Pixel &a, const Pixel &b) {
  return std::memcmp(a.c, b.c, sizeof a.c) == 0;
}

// Whole-word lookup in a space-separated extension string.
bool has_extension(const char *list, const char *name) {
  if (!list) return false;
  const size_t n = std::strlen(name);
  for (const char *p = list; (p = std::strstr(p, name)); p += n)
    if ((p == list || p[-1] == ' ') && (p[n] == ' ' || p[n] == '\0')) return true;
  return false;
}

// Exactly one non-software EGL device must advertise the assigned render node.
const char *find_device(unsigned int want_major, unsigned int want_minor,
                        EGLDeviceEXT *found) {
  const char *client = eglQueryString(EGL_NO_DISPLAY, EGL_EXTENSIONS);
  if (!has_extension(client, "EGL_EXT_platform_device") ||
      !(has_extension(client, "EGL_EXT_device_base") ||
        (has_extension(client, "EGL_EXT_device_enumeration") &&
         has_extension(client, "EGL_EXT_device_query"))))
    return "egl_client_extensions";

  auto query_devices = reinterpret_cast<PFNEGLQUERYDEVICESEXTPROC>(
      eglGetProcAddress("eglQueryDevicesEXT"));
  auto query_string = reinterpret_cast<PFNEGLQUERYDEVICESTRINGEXTPROC>(
      eglGetProcAddress("eglQueryDeviceStringEXT"));
  if (!query_devices || !query_string) return "egl_device_entrypoints";

  constexpr EGLint kMax = 64;
  EGLDeviceEXT devices[kMax];
  EGLint count = 0;
  if (!query_devices(kMax, devices, &count) || count < 1 || count >= kMax)
    return "egl_query_devices";

  int hits = 0;
  for (EGLint i = 0; i < count; ++i) {
    const char *ext = query_string(devices[i], EGL_EXTENSIONS);
    if (has_extension(ext, "EGL_MESA_device_software") ||
        !has_extension(ext, "EGL_EXT_device_drm_render_node"))
      continue;
    const char *node = query_string(devices[i], EGL_DRM_RENDER_NODE_FILE_EXT);
    struct stat st;
    if (node && stat(node, &st) == 0 && S_ISCHR(st.st_mode) &&
        major(st.st_rdev) == want_major && minor(st.st_rdev) == want_minor) {
      *found = devices[i];
      ++hits;
    }
  }
  char text[16];
  std::snprintf(text, sizeof text, "%d", count);
  emit("egl_devices", text);
  std::snprintf(text, sizeof text, "%d", hits);
  emit("egl_device_matches", text);
  return hits == 1 ? nullptr : "egl_device_match";
}

const char *create_context(EGLDeviceEXT device, Egl &egl) {
  auto get_display = reinterpret_cast<PFNEGLGETPLATFORMDISPLAYEXTPROC>(
      eglGetProcAddress("eglGetPlatformDisplayEXT"));
  if (!get_display) return "egl_device_entrypoints";
  egl.display = get_display(EGL_PLATFORM_DEVICE_EXT, device, nullptr);
  if (egl.display == EGL_NO_DISPLAY) return "egl_display";
  if (!eglInitialize(egl.display, nullptr, nullptr)) return "egl_initialize";

  const char *vendor = eglQueryString(egl.display, EGL_VENDOR);
  const char *version = eglQueryString(egl.display, EGL_VERSION);
  if (!vendor || !version) return "egl_strings";
  emit("egl_vendor", vendor);
  emit("egl_version", version);
  if (std::strcmp(vendor, "Mesa Project") != 0) return "egl_vendor";
  if (!has_extension(eglQueryString(egl.display, EGL_EXTENSIONS),
                     "EGL_KHR_surfaceless_context"))
    return "egl_surfaceless";

  if (!eglBindAPI(EGL_OPENGL_API)) return "egl_bind_api";
  const EGLint config_attributes[] = {EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
                                      EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT,
                                      EGL_NONE};
  EGLConfig config;
  EGLint configs = 0;
  if (!eglChooseConfig(egl.display, config_attributes, &config, 1, &configs) ||
      configs != 1)
    return "egl_config";
  const EGLint context_attributes[] = {
      EGL_CONTEXT_MAJOR_VERSION, 3, EGL_CONTEXT_MINOR_VERSION, 3,
      EGL_CONTEXT_OPENGL_PROFILE_MASK, EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT,
      EGL_NONE};
  egl.context = eglCreateContext(egl.display, config, EGL_NO_CONTEXT,
                                 context_attributes);
  if (egl.context == EGL_NO_CONTEXT) return "egl_context";
  if (!eglMakeCurrent(egl.display, EGL_NO_SURFACE, EGL_NO_SURFACE, egl.context))
    return "egl_make_current";
  return nullptr;
}

// Mesa silently retries a failed EGL initialization in software, so a working
// context proves nothing: the live renderer and device UUID must both agree.
const char *check_identity(const unsigned char *uuid) {
  const auto text = [](GLenum name) {
    return reinterpret_cast<const char *>(glGetString(name));
  };
  const char *vendor = text(GL_VENDOR);
  const char *renderer = text(GL_RENDERER);
  const char *version = text(GL_VERSION);
  if (!vendor || !renderer || !version) return "gl_strings";
  emit("gl_vendor", vendor);
  emit("gl_renderer", renderer);
  emit("gl_version", version);
  if (std::strncmp(renderer, "zink Vulkan ", 12) != 0 ||
      !std::strstr(renderer, "NVIDIA_PROPRIETARY") ||
      std::strstr(renderer, "llvmpipe") || std::strstr(renderer, "lavapipe") ||
      std::strstr(renderer, "softpipe") || std::strstr(renderer, "SwiftShader"))
    return "gl_renderer";
  if (std::strcmp(vendor, "Mesa") != 0 || !std::strstr(version, "Mesa "))
    return "gl_not_mesa";

  GLint extensions = 0;
  glGetIntegerv(GL_NUM_EXTENSIONS, &extensions);
  bool memory_object = false, memory_object_fd = false;
  for (GLint i = 0; i < extensions; ++i) {
    const char *name = reinterpret_cast<const char *>(glGetStringi(GL_EXTENSIONS, i));
    if (!name) return "gl_strings";
    memory_object |= std::strcmp(name, "GL_EXT_memory_object") == 0;
    memory_object_fd |= std::strcmp(name, "GL_EXT_memory_object_fd") == 0;
  }
  emit("gl_ext_memory_object", memory_object ? "true" : "false");
  emit("gl_ext_memory_object_fd", memory_object_fd ? "true" : "false");
  if (!memory_object) return "gl_memory_object";

  auto get_bytes = reinterpret_cast<GetUnsignedByteIndexed>(
      eglGetProcAddress("glGetUnsignedBytei_vEXT"));
  if (!get_bytes) return "gl_uuid_entrypoint";
  GLint uuids = 0;
  glGetIntegerv(kNumDeviceUuids, &uuids);
  if (glGetError() != GL_NO_ERROR || uuids != 1) return "gl_uuid_count";
  GLubyte live[16] = {};
  get_bytes(kDeviceUuid, 0, live);
  if (glGetError() != GL_NO_ERROR) return "gl_uuid_query";
  const bool same = std::memcmp(live, uuid, sizeof live) == 0;
  emit("uuid_match", same ? "true" : "false");
  return same ? nullptr : "gl_uuid_mismatch";
}

bool wait_for_gpu() {
  GLsync fence = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
  if (!fence) return false;
  const GLenum state =
      glClientWaitSync(fence, GL_SYNC_FLUSH_COMMANDS_BIT, kFenceTimeoutNs);
  glDeleteSync(fence);
  return state == GL_ALREADY_SIGNALED || state == GL_CONDITION_SATISFIED;
}

Pixel read_pixel(const int (&at)[2]) {
  Pixel p{};
  glReadPixels(at[0], at[1], 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, p.c);
  return p;
}

// Objects are not deleted individually; destroying the context releases them.
const char *draw() {
  GLuint color = 0, framebuffer = 0, vertex_array = 0;
  glGenRenderbuffers(1, &color);
  glBindRenderbuffer(GL_RENDERBUFFER, color);
  glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, kSize, kSize);
  glGenFramebuffers(1, &framebuffer);
  glBindFramebuffer(GL_FRAMEBUFFER, framebuffer);
  glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, color);
  if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
    return "gl_framebuffer";
  glViewport(0, 0, kSize, kSize);
  glDisable(GL_DITHER);

  glClearColor(kClear.c[0] / 255.0f, kClear.c[1] / 255.0f, kClear.c[2] / 255.0f,
               kClear.c[3] / 255.0f);
  glClear(GL_COLOR_BUFFER_BIT);
  if (!wait_for_gpu()) return "gl_clear_wait";
  const Pixel cleared = read_pixel(kInside);
  if (glGetError() != GL_NO_ERROR) return "gl_clear_error";
  emit("clear_expected", kClear);
  emit("clear_actual", cleared);
  if (!matches(cleared, kClear)) return "gl_clear_readback";

  const GLuint program = glCreateProgram();
  const struct {
    GLenum type;
    const char *source;
  } stages[] = {{GL_VERTEX_SHADER, kVertexShader}, {GL_FRAGMENT_SHADER, kFragmentShader}};
  for (const auto &stage : stages) {
    const GLuint shader = glCreateShader(stage.type);
    glShaderSource(shader, 1, &stage.source, nullptr);
    glCompileShader(shader);
    GLint ok = GL_FALSE;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
    if (ok != GL_TRUE) return "gl_shader_compile";
    glAttachShader(program, shader);
  }
  glLinkProgram(program);
  GLint linked = GL_FALSE;
  glGetProgramiv(program, GL_LINK_STATUS, &linked);
  if (linked != GL_TRUE) return "gl_program_link";
  glUseProgram(program);
  glGenVertexArrays(1, &vertex_array);
  glBindVertexArray(vertex_array);
  glDrawArrays(GL_TRIANGLES, 0, 3);
  if (!wait_for_gpu()) return "gl_draw_wait";
  const Pixel inside = read_pixel(kInside);
  const Pixel outside = read_pixel(kOutside);
  if (glGetError() != GL_NO_ERROR) return "gl_draw_error";
  emit("inside_xy", "32,24");
  emit("inside_expected", kTriangle);
  emit("inside_actual", inside);
  emit("outside_xy", "4,4");
  emit("outside_expected", kClear);
  emit("outside_actual", outside);
  if (!matches(inside, kTriangle) || !matches(outside, kClear))
    return "gl_draw_readback";

  // Negative control: the same comparator, fed the real interior readback and
  // a deliberately wrong expectation (the clear colour), must reject it.
  const bool accepted = matches(inside, kClear);
  emit("negative_expected", kClear);
  emit("negative_match", accepted ? "true" : "false");
  return accepted ? "gl_negative_control" : nullptr;
}

}  // namespace

int render_zink(const unsigned char *uuid, unsigned int render_major,
                unsigned int render_minor) {
  Egl egl;
  EGLDeviceEXT device = EGL_NO_DEVICE_EXT;
  const char *failure = find_device(render_major, render_minor, &device);
  if (!failure) failure = create_context(device, egl);
  if (!failure) failure = check_identity(uuid);
  if (!failure) failure = draw();

  if (egl.display != EGL_NO_DISPLAY) {
    eglMakeCurrent(egl.display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    if (egl.context != EGL_NO_CONTEXT) eglDestroyContext(egl.display, egl.context);
    eglTerminate(egl.display);
  }
  if (failure) emit("fail", failure);
  emit("status", failure ? "fail" : "pass");
  return failure ? 1 : 0;
}
