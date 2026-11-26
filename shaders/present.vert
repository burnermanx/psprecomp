#version 450
// Direct present (Vulkan backend): a quad from the vertex index. rect = x0, y0, x1, y1 in clip space.
layout(push_constant) uniform PC { vec4 rect; } pc;
layout(location = 0) out vec2 uv;
void main() {
    vec2 c = vec2(float(gl_VertexIndex & 1), float((gl_VertexIndex >> 1) & 1));
    gl_Position = vec4(mix(pc.rect.xy, pc.rect.zw, c), 0.0, 1.0);
    uv = c;
}
