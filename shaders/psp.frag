#version 450
/* PSP GE fragment: texture sample, texture function, color test, alpha test.
 *
 * The push constant carries the draw state the shader needs. Bit layout of
 * `flags` is defined by render_vulkan.c next to vk_push_constants; keep the
 * two in sync.
 *
 * Sampling is done with texelFetch (at 1x; above 1x bilinear uses the sampler, see sample_hw) and explicit wrapping so that the software
 * backend (src/render.c tex_sample) and this shader agree texel for texel.
 * The sampler's own filter is deliberately unused: bilinear is spelled out
 * here because the wrap mode has to be applied per tap. */

layout(location = 0) in vec4 v_color;
layout(location = 1) in vec2 v_uv;

layout(location = 0) out vec4 o_color;

layout(push_constant) uniform PC {
    int  tex_w;
    int  tex_h;
    uint flags;
    uint tex_env;
    uint ctest_ref;  /* bits 0..23: 0x00BBGGRR ref, bits 24..25: func, bit 31: enable */
    uint ctest_mask; /* bits 0..23: 0x00BBGGRR mask */
} pc;

layout(set = 0, binding = 0) uniform sampler2D tex;

const uint F_CLEAR    = 1u;
const uint F_TEX      = 2u;
const uint F_CLAMP_U  = 4u;
const uint F_CLAMP_V  = 8u;
const uint F_ALPHA    = 128u;
const uint F_DOUBLE   = 256u;
const uint F_ATEST    = 512u;
const uint F_BILINEAR = 8192u;
const uint F_HWLINEAR = 16384u;   /* with F_BILINEAR: the sampler's LINEAR filter (above 1x) */
const uint F_MIPS     = 32768u;   /* the image has mip levels (pack texture, EMOTIONALSENSE_PACK_MIPS): the sampler picks the level */

/* Wrap one tap coordinate. Clamp and power-of-two mirror are the only modes
 * the GE has. */
ivec2 wrap_tap(ivec2 p) {
    if ((pc.flags & F_CLAMP_U) != 0u) p.x = clamp(p.x, 0, pc.tex_w - 1);
    else                              p.x = p.x & (pc.tex_w - 1);
    if ((pc.flags & F_CLAMP_V) != 0u) p.y = clamp(p.y, 0, pc.tex_h - 1);
    else                              p.y = p.y & (pc.tex_h - 1);
    return p;
}

ivec4 tap(ivec2 p) {
    return ivec4(clamp(texelFetch(tex, wrap_tap(p), 0) * 255.0 + 0.5, 0.0, 255.0));
}

/* floor(x / 255) without an integer division (emulated, slow on mobile GPUs such as Adreno 5xx):
 * exact for 0 <= x <= 65789; the largest value here is 255 * 255 + 127. */
int div255(int x) {
    return (x + 1 + ((x + 1) >> 8)) >> 8;
}

/* Texel centres are at i+0.5, so the four taps around a sample point are the
 * floor of (uv - 0.5) and its neighbours. Done on whole vec4s (the wrap once per
 * axis, not per tap) with the same float operations as lerp8 per channel, so the
 * result is unchanged; the per-channel integer form cost a mobile GPU (Adreno 5xx)
 * about 5 ms per frame at 2x. */
int wrap_x(int x) {
    return (pc.flags & F_CLAMP_U) != 0u ? clamp(x, 0, pc.tex_w - 1) : (x & (pc.tex_w - 1));
}

int wrap_y(int y) {
    return (pc.flags & F_CLAMP_V) != 0u ? clamp(y, 0, pc.tex_h - 1) : (y & (pc.tex_h - 1));
}

/* tap() as floats: whole numbers 0..255 */
vec4 tapf(int x, int y) {
    return floor(clamp(texelFetch(tex, ivec2(x, y), 0) * 255.0 + 0.5, 0.0, 255.0));
}

ivec4 sample_bilinear(vec2 uv) {
    vec2 p = uv - vec2(0.5);
    vec2 f0 = floor(p);
    vec2 f = p - f0;
    ivec2 i0 = ivec2(f0);
    int x0 = wrap_x(i0.x), x1 = wrap_x(i0.x + 1);
    int y0 = wrap_y(i0.y), y1 = wrap_y(i0.y + 1);
    vec4 c00 = tapf(x0, y0), c10 = tapf(x1, y0), c01 = tapf(x0, y1), c11 = tapf(x1, y1);
    vec4 top = floor(c00 + (c10 - c00) * f.x + 0.5);
    vec4 bot = floor(c01 + (c11 - c01) * f.x + 0.5);
    return ivec4(floor(top + (bot - top) * f.y + 0.5));
}

/* Colour-keyed draw (Color Test "not equal", the key is the colour that is discarded): filtering across the key mixes it into the
 * art beside it and the mix escapes the test as a purple fringe (above 1x the sample point is no longer a texel centre). So a sample
 * whose nearest texel is the key stays the key (and is discarded), any other one is filtered from the taps that are not the key. */
bool is_key(vec4 t) {
    uint mask = pc.ctest_mask & 0x00FFFFFFu;
    uint rgb = uint(t.r) | (uint(t.g) << 8) | (uint(t.b) << 16);
    return (rgb & mask) == ((pc.ctest_ref & 0x00FFFFFFu) & mask);
}

ivec4 sample_keyed(vec2 uv) {
    vec4 nr = tapf(wrap_x(int(floor(uv.x))), wrap_y(int(floor(uv.y))));
    if (is_key(nr)) return ivec4(nr);
    vec2 p = uv - vec2(0.5);
    vec2 f0 = floor(p);
    vec2 f = p - f0;
    ivec2 i0 = ivec2(f0);
    int x0 = wrap_x(i0.x), x1 = wrap_x(i0.x + 1);
    int y0 = wrap_y(i0.y), y1 = wrap_y(i0.y + 1);
    vec4 c00 = tapf(x0, y0), c10 = tapf(x1, y0), c01 = tapf(x0, y1), c11 = tapf(x1, y1);
    float w00 = is_key(c00) ? 0.0 : (1.0 - f.x) * (1.0 - f.y);
    float w10 = is_key(c10) ? 0.0 : f.x * (1.0 - f.y);
    float w01 = is_key(c01) ? 0.0 : (1.0 - f.x) * f.y;
    float w11 = is_key(c11) ? 0.0 : f.x * f.y;
    return ivec4(floor((c00 * w00 + c10 * w10 + c01 * w01 + c11 * w11) / (w00 + w10 + w01 + w11) + 0.5));
}

/* Bilinear by the sampler (only above 1x, where the software renderer cannot be the
 * reference). The linear sampler repeats, which for a power-of-two size is the same as
 * `& (w-1)`; clamp is done here by pulling the coordinate to the centres of the edge
 * texels, which is what clamp-to-edge does. Differs from sample_bilinear by rounding
 * only (the sampler weights have 8 fractional bits). */
ivec4 sample_hw(vec2 uv) {
    vec2 sz = vec2(pc.tex_w, pc.tex_h);
    if ((pc.flags & F_CLAMP_U) != 0u) uv.x = clamp(uv.x, 0.5, sz.x - 0.5);
    if ((pc.flags & F_CLAMP_V) != 0u) uv.y = clamp(uv.y, 0.5, sz.y - 0.5);
    return ivec4(clamp(texture(tex, uv / sz) * 255.0 + 0.5, 0.0, 255.0));
}

/* Texture function: combine the texel `t` with the fragment colour `c`.
 * Mirrors src/render.c tex_combine. */
ivec4 combine(ivec4 t, ivec4 c) {
    uint fmt = (pc.flags >> 4) & 7u;
    bool use_alpha = (pc.flags & F_ALPHA) != 0u;
    int r, g, b, a;

    if (fmt == 0u) {                      /* modulate */
        r = div255(t.r * c.r + 127);
        g = div255(t.g * c.g + 127);
        b = div255(t.b * c.b + 127);
        a = use_alpha ? div255(t.a * c.a + 127) : c.a;
    } else if (fmt == 1u) {               /* decal */
        if (use_alpha) {
            r = div255(t.r * t.a + c.r * (255 - t.a) + 127);
            g = div255(t.g * t.a + c.g * (255 - t.a) + 127);
            b = div255(t.b * t.a + c.b * (255 - t.a) + 127);
        } else {
            r = t.r; g = t.g; b = t.b;
        }
        a = c.a;
    } else if (fmt == 2u) {               /* blend towards tex_env */
        int er = int(pc.tex_env & 255u);
        int eg = int((pc.tex_env >> 8) & 255u);
        int eb = int((pc.tex_env >> 16) & 255u);
        r = div255(c.r * (255 - t.r) + er * t.r + 127);
        g = div255(c.g * (255 - t.g) + eg * t.g + 127);
        b = div255(c.b * (255 - t.b) + eb * t.b + 127);
        a = use_alpha ? div255(t.a * c.a + 127) : c.a;
    } else if (fmt == 3u) {               /* replace */
        r = t.r; g = t.g; b = t.b;
        a = use_alpha ? t.a : c.a;
    } else {                              /* add */
        r = t.r + c.r; g = t.g + c.g; b = t.b + c.b;
        a = use_alpha ? div255(t.a * c.a + 127) : c.a;
    }

    if ((pc.flags & F_DOUBLE) != 0u) { r *= 2; g *= 2; b *= 2; }
    return ivec4(r, g, b, a);
}

void main() {
    ivec4 c = ivec4(clamp(v_color * 255.0 + 0.5, 0.0, 255.0));
    ivec4 outc = c;

    bool textured = (pc.flags & F_CLEAR) == 0u &&
                    (pc.flags & F_TEX) != 0u && pc.tex_w > 0 && pc.tex_h > 0;
    if (textured) {
        ivec4 t;
        if ((pc.flags & F_MIPS) != 0u)           t = sample_hw(v_uv);
        else if ((pc.flags & F_BILINEAR) == 0u)  t = tap(ivec2(floor(v_uv)));
        else if ((pc.ctest_ref & 0x80000000u) != 0u && ((pc.ctest_ref >> 24) & 3u) == 3u) t = sample_keyed(v_uv);
        else if ((pc.flags & F_HWLINEAR) != 0u)  t = sample_hw(v_uv);
        else                                     t = sample_bilinear(v_uv);
        outc = clamp(combine(t, c), ivec4(0), ivec4(255));
    }

    if ((pc.flags & F_CLEAR) == 0u && (pc.ctest_ref & 0x80000000u) != 0u) {
        uint cf = (pc.ctest_ref >> 24) & 3u;
        uint mask = pc.ctest_mask & 0x00FFFFFFu;
        uint rgb = uint(outc.r) | (uint(outc.g) << 8) | (uint(outc.b) << 16);
        uint msrc = rgb & mask;
        uint mref = (pc.ctest_ref & 0x00FFFFFFu) & mask;
        bool cpass;
        if (cf == 0u)      cpass = false;
        else if (cf == 1u) cpass = true;
        else if (cf == 2u) cpass = (msrc == mref);
        else               cpass = (msrc != mref);
        if (!cpass) discard;
    }

    if ((pc.flags & F_ATEST) != 0u) {
        uint f = (pc.flags >> 10) & 7u;
        int ref = int((pc.flags >> 16) & 255u);
        int mask = int((pc.flags >> 24) & 255u);
        int a = outc.a & mask, rr = ref & mask;
        bool pass;
        if (f == 0u)      pass = false;
        else if (f == 1u) pass = true;
        else if (f == 2u) pass = (a == rr);
        else if (f == 3u) pass = (a != rr);
        else if (f == 4u) pass = (a < rr);
        else if (f == 5u) pass = (a <= rr);
        else if (f == 6u) pass = (a > rr);
        else              pass = (a >= rr);
        if (!pass) discard;
    }

    o_color = vec4(outc) * (1.0 / 255.0);
}
