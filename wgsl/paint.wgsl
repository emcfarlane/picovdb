// Paints the surface voxels of a grid. A paint is a WGSL function,
// paintAt(p, n), of a point on the surface and the normal there. The host
// generates it from the paint library and the paint's name. It goes over
// the colors that the grid has.

struct PaintParams {
    origin: vec3<f32>, // voxel origin of the key space, absolute voxels
    half_width: f32,
}

@group(0) @binding(0) var<uniform> params: PaintParams;

fn newColor(j: u32, n: u32) -> u32 {
    // These keep the bindings in the layout when the paint ignores them.
    _ = args[0];
    _ = image;
    _ = image_sampler;
    let point = surfacePoint(j, n);
    let paint = paintAt(point.position + params.origin, point.normal);
    let alpha = clamp(paint.a, 0.0, 1.0);
    // Room for new colors is all zeros, which is bare.
    let below = unpack4x8unorm(w_data[w_colorIndex(w_color_start, j, n)]);
    let below_alpha = below.a * (1.0 - alpha);
    let total = alpha + below_alpha;
    if (total <= 0.0) {
        return 0u;
    }
    let light = ((clamp(paint.rgb, vec3<f32>(0.0), vec3<f32>(1.0)) * alpha) + (picovdbLinearFromSrgb(below.rgb) * below_alpha)) / total;
    return pack4x8unorm(vec4<f32>(picovdbSrgbFromLinear(light), total));
}
