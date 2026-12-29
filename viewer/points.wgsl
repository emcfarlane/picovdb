// Draws a grid of points as small balls, as an example of picovdbGetPointPosition. This file goes
// after picovdb.wgsl and scene.wgsl, and uses the bindings, constants and functions of the last one.
//
// - ball_corner and find_ball draw each ball on a square that faces the camera. They write the point
//   and the distance of each pixel.
// - draw_points works out the light of each pixel.

struct Points {
    matrix: mat4x4f, // from voxels to clip space
    eye: vec3f,
    shift: vec2f, // where the rays go through their pixels, from 0 to 1
    grid: u32,
    first_leaf: u32,
    leaf_count: u32,
    count: u32,
    step: u32, // one of so many points is drawn, with the size of all of them
}

@group(2) @binding(0) var<uniform> points: Points;
@group(2) @binding(1) var picture: texture_2d<u32>;
// For each point, or one for all points.
@group(2) @binding(2) var<storage> colors: array<u32>; // the square roots of red, green and blue, as unorm8
@group(2) @binding(3) var<storage> radii: array<f32>; // in voxels

fn point_position(point: u32) -> vec3f {
    return picovdbGetPointPosition(points.grid, points.first_leaf, points.leaf_count, point);
}

struct Corner {
    @builtin(position) position: vec4f,
    @location(0) way: vec3f, // from the eye
    @location(1) @interpolate(flat, either) center: vec3f, // the same way
    @location(2) @interpolate(flat, either) point: u32,
    @location(3) @interpolate(flat, either) radius: f32,
}

// The point that an instance draws. It is a random one of each step, or the picture would show the
// order of the points in their voxels.
fn point_of(instance: u32) -> u32 {
    let hash = (instance ^ (instance >> 15u)) * 0x2C1B3C6Du;
    return min(instance * points.step + (hash ^ (hash >> 12u)) % points.step, points.count - 1u);
}

@vertex
fn ball_corner(@builtin(vertex_index) index: u32, @builtin(instance_index) instance: u32) -> Corner {
    let point = point_of(instance);
    let center = point_position(point) - points.eye;
    let distance = length(center);
    let ahead = center / distance;
    let side = normalize(cross(ahead, select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), abs(ahead.y) < 0.9)));
    // Rays that touch the ball pass its center a little further away than the radius.
    // Fewer balls hide as much as all of them if their areas add up to the same.
    let radius = radii[min(point, arrayLength(&radii) - 1u)] * sqrt(f32(points.step));
    let share = min(radius / distance, 0.99);
    let at = (vec2f(f32(index & 1u), f32(index >> 1u)) * 2.0 - 1.0) * radius / sqrt(1.0 - share * share);
    let way = center + at.x * side + at.y * cross(side, ahead);
    return Corner(points.matrix * vec4f(points.eye + way, 1.0), way, center, point, radius);
}

struct Found {
    @location(0) found: vec2u, // the point, and the distance as the bits of an f32
    @builtin(frag_depth) depth: f32,
}

const NOTHING = 0xFFFFFFFFu; // the point of a pixel without a ball

@fragment
fn find_ball(in: Corner) -> Found {
    let direction = normalize(in.way);
    let along = dot(in.center, direction);
    let away = in.center - along * direction;
    let half_squared = in.radius * in.radius - dot(away, away);
    let distance = along - sqrt(max(half_squared, 0.0));
    if (half_squared < 0.0 || distance <= 0.0) { discard; }
    // Depth is NEAR in figure.ts divided by how far ahead a point is. Any closer than NEAR gets 1.
    return Found(vec2u(in.point, bitcast<u32>(distance)), min(in.position.z * length(in.way) / distance, 1.0));
}

@compute @workgroup_size(8, 8)
fn draw_points(@builtin(global_invocation_id) id: vec3u) {
    pixel = id.xy;
    if (any(pixel >= view.size)) { return; }
    let found = textureLoad(picture, pixel, 0).xy;
    if (found.x == NOTHING) {
        add_sample(BACKGROUND);
        return;
    }
    let at = (vec2f(pixel) + points.shift) / vec2f(view.size) * 2.0 - 1.0;
    let direction = normalize(view.forward + at.x * view.right - at.y * view.up);
    let position = view.eye + direction * bitcast<f32>(found.y);
    let normal = normalize(position - point_position(found.x));
    // The same light as that of a solid while something moves, without shadows.
    let key = KEY / PI * max(dot(normal, view.to_key), 0.0);
    let shine = 0.5 * pow(max(dot(normal, normalize(view.to_key - direction)), 0.0), 90.0);
    let root = unpack4x8unorm(colors[min(found.x, arrayLength(&colors) - 1u)]).rgb;
    let color = root * root;
    add_sample(key * (color + shine) + color * mix(BACKGROUND * 0.4, SKY * 0.8, 0.5 + 0.5 * normal.y));
}
