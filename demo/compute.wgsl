struct Input {
    camera_matrix: mat4x4f,
    fov_scale: f32, // tan(fov * 0.5)
    time_delta: f32,
    pixel_radius: f32, // Cone spread per unit distance: 1 / (resolution.y * focal_length)
    debug_iterations: u32, // 0 = normal rendering, 1 = debug iteration heatmap
}

// --- Object types ---
const OBJECT_TYPE_UNKNOWN: u32 = 0u;
const OBJECT_TYPE_VDB: u32 = 1u;
const OBJECT_TYPE_SDF: u32 = 2u;

struct Object { // 144
    object_type: u32,
    type_index: u32,
    material_index: u32,
    extinction: f32, // How much light fog of density 1 takes away, per unit of the world.
    transform: mat4x4f,
    transform_inverse: mat4x4f,
}

struct Material { // 32
    color: vec3f,
    albedo: f32,
    metallic: f32,
    roughness: f32,
    _pad: array<f32, 2>,
}

// --- Bind group 0: per-frame ---
@group(0) @binding(0) var<uniform> input: Input;
@group(0) @binding(1) var<storage> objects: array<Object>;
@group(0) @binding(2) var<storage, read> skyState: SkyState;

// -- Bind group 1: data ---
@group(1) @binding(0) var<storage> picovdb_grids: array<PicoVDBGrid>;
@group(1) @binding(1) var<storage> picovdb_roots: array<PicoVDBRoot>;
@group(1) @binding(2) var<storage> picovdb_uppers: array<PicoVDBUpper>;
@group(1) @binding(3) var<storage> picovdb_lowers: array<PicoVDBLower>;
@group(1) @binding(4) var<storage> picovdb_leaves: array<PicoVDBLeaf>;
@group(1) @binding(5) var<storage> picovdb_buffer: array<u32>;
@group(1) @binding(6) var picovdb_leaps: texture_3d<u32>;
@group(1) @binding(7) var picovdb_bricks: texture_3d<f32>;
@group(1) @binding(8) var picovdb_sampler: sampler;

// --- Bind group 2: pass ---
@group(2) @binding(0) var output_texture: texture_storage_2d<rgba8unorm, write>;
// The packed Intersection of each pixel. cameraMain writes it and shadeMain reads
// it. It is a texture because the other bind groups use all 8 storage buffers of
// the default limit.
@group(2) @binding(1) var surface_output: texture_storage_2d<rgba32uint, write>;
@group(2) @binding(2) var surface_texture: texture_2d<u32>;

const MAX_DIST: f32 = 1e7;
const SHADOW: f32 = 1e7;

struct Intersection {
    distance: f32,
    object_index: i32,
    iterations: u32,
    normal: vec3f,
    paint: vec4f, // all zeros when bare
}

fn no_intersection() -> Intersection {
    return Intersection(MAX_DIST, -1, 0, vec3f(0, 0, 1), vec4f(0));
}

fn pack_intersection(hit: Intersection) -> vec4u {
    // Octahedral encoding: the lower half is folded over the upper half.
    let n = hit.normal / dot(abs(hit.normal), vec3f(1.0));
    let sides = select(vec2f(-1.0), vec2f(1.0), n.xy >= vec2f(0.0));
    let normal = pack2x16snorm(select(n.xy, (1.0 - abs(n.yx)) * sides, n.z < 0.0));
    // The square root keeps more precision for dark paint in 8 bits.
    let paint = pack4x8unorm(vec4f(sqrt(hit.paint.rgb), hit.paint.a));
    let object = u32(hit.object_index + 1) | (min(hit.iterations, 0xFFFFu) << 16u);
    return vec4u(bitcast<u32>(hit.distance), normal, paint, object);
}

fn unpack_intersection(packed: vec4u) -> Intersection {
    let p = unpack2x16snorm(packed.y);
    var n = vec3f(p, 1.0 - abs(p.x) - abs(p.y));
    let fold = max(-n.z, 0.0);
    n = vec3f(n.xy - select(vec2f(-fold), vec2f(fold), n.xy >= vec2f(0.0)), n.z);
    let paint = unpack4x8unorm(packed.z);
    return Intersection(bitcast<f32>(packed.x), i32(packed.w & 0xFFFFu) - 1, packed.w >> 16u, normalize(n), vec4f(paint.rgb * paint.rgb, paint.a));
}

struct Ray {
    origin: vec3f,
    direction: vec3f,
}

fn intersect_picovdb(ray: Ray, grid_index: u32, hit_paint: ptr<function, vec4f>) -> PicoVDBHit {
    let grid = &picovdb_grids[grid_index];

    // A camera inside the solid hits it right away. A single voxel's sign is
    // enough to tell.
    if (all(ray.origin >= vec3f((*grid).boundsMin)) && all(ray.origin < vec3f((*grid).boundsMax + vec3i(1)))) {
        var accessor: PicoVDBReadAccessor;
        picovdbReadAccessorInit(&accessor, grid_index);
        let res = picovdbReadAccessorGetLevelIndex(&accessor, vec3i(floor(ray.origin)));
        if (picovdbGetValue(grid_index, res.index) < 0.0) {
            return PicoVDBHit(true, 0.0, -ray.direction, PicoVDBLevel(grid_index, 1.0), 0u, vec3i(floor(ray.origin)));
        }
    }

    let index_ray = PicoVDBRay(ray.origin, 0.0, ray.direction, MAX_DIST, 0.0, input.pixel_radius);
    var hit = picovdbTrace(grid_index, index_ray);
    if (hit.hit) {
        hit.normal = picovdbHitNormal(index_ray, hit);
        *hit_paint = picovdbHitColor(index_ray, hit);
    }
    return hit;
}

fn intersect_sdf(
    ray: Ray,
    index: u32,
    hit_distance: ptr<function, f32>,
    hit_normal: ptr<function, vec3f>,
    iterations: ptr<function, u32>,
) -> bool {
    switch index {
        case 0u: { // ground plane at y=0 in index space
            if ray.direction.y >= 0.0 || abs(ray.direction.y) < 0.001 {
                return false;
            }
            let t = -ray.origin.y / ray.direction.y;
            if t < 0.001 {
                return false;
            }
            *hit_distance = t;
            *hit_normal = vec3f(0, 1, 0);
            return true;
        }
        case default: { return false; }
    }
}

fn intersect_scene(world_ray: Ray) -> Intersection {
    var min_hit = no_intersection();
    for (var i = 0i; i < i32(arrayLength(&objects)); i++) {
        let obj = objects[i];
        let idx_origin = (obj.transform * vec4f(world_ray.origin, 1.0)).xyz;
        let idx_dir_unnorm = (obj.transform * vec4f(world_ray.direction, 0.0)).xyz;
        let idx_direction = normalize(idx_dir_unnorm);
        let index_ray = Ray(idx_origin, idx_direction);

        var hit = false;
        var hit_distance = MAX_DIST;
        var hit_normal = vec3f(0);
        var hit_paint = vec4f(0);
        var hit_iterations = 0u;
        switch obj.object_type {
            case OBJECT_TYPE_VDB: {
                // Fog has no surface. trace_fog draws it.
                if (picovdb_grids[obj.type_index].kind == PICOVDB_KIND_DISTANCE) {
                    let vdb_hit = intersect_picovdb(index_ray, obj.type_index, &hit_paint);
                    hit = vdb_hit.hit;
                    hit_distance = vdb_hit.distance;
                    hit_normal = vdb_hit.normal;
                    hit_iterations = vdb_hit.steps;
                }
            }
            case OBJECT_TYPE_SDF: {
                hit = intersect_sdf(index_ray, obj.type_index, &hit_distance, &hit_normal, &hit_iterations);
            }
            case default: { 
                hit = false;
            }
        }
        min_hit.iterations += hit_iterations;
        if !hit {
            continue;
        }
        let index_hit_point = index_ray.origin + index_ray.direction * hit_distance;
        let world_hit_point = (obj.transform_inverse * vec4f(index_hit_point, 1.0)).xyz;
        let world_distance = length(world_hit_point - world_ray.origin);
        if world_distance >= min_hit.distance {
            continue;
        }

        min_hit.distance = world_distance;
        min_hit.object_index = i;
        min_hit.paint = hit_paint;
        min_hit.normal = (obj.transform_inverse * vec4f(hit_normal, 0.0)).xyz;
    }
    return min_hit;
}

// How much is between a point and the sun: exp(-depth) of its light arrives.
// Behind a solid it is SHADOW. pixel_width is that of the pixel which the light
// falls on. Stops once the depth is over the limit.
fn trace_sun(position: vec3f, pixel_width: f32, limit: f32) -> f32 {
    var depth = 0.0;
    for (var i = 0i; i < i32(arrayLength(&objects)); i++) {
        let obj = objects[i];
        let origin = (obj.transform * vec4f(position, 1.0)).xyz;
        let along = (obj.transform * vec4f(skyState.sunDirection, 0.0)).xyz;
        let scale = length(along); // voxels per unit of the world
        let ray = PicoVDBRay(origin, 0.0, along / scale, MAX_DIST, pixel_width * scale, 0.0);

        switch obj.object_type {
            case OBJECT_TYPE_VDB: {
                if (picovdb_grids[obj.type_index].kind == PICOVDB_KIND_DISTANCE) {
                    if (picovdbTrace(obj.type_index, ray).hit) { return SHADOW; }
                } else {
                    let extinction = obj.extinction / scale;
                    var wide = ray;
                    wide.width = max(ray.width, FOG_SHADOW_WIDTH);
                    depth += picovdbFogDepth(obj.type_index, wide, (limit - depth) / extinction) * extinction;
                    if (depth >= limit) { return depth; }
                }
            }
            case OBJECT_TYPE_SDF: {
                var hit_distance = MAX_DIST;
                var hit_normal = vec3f(0);
                var hit_iterations = 0u;
                if (intersect_sdf(Ray(origin, ray.direction), obj.type_index, &hit_distance, &hit_normal, &hit_iterations)) { return SHADOW; }
            }
            case default: {}
        }
    }
    return depth;
}

fn generate_camera_ray(screen_coord: vec2f, screen_size: vec2f) -> Ray {
    // Convert to normalized coordinates [-1, 1k
    let uv = (screen_coord / screen_size) * 2.0 - 1.0;

    // Calculate aspect ratio
    let aspect_ratio = screen_size.x / screen_size.y;

    // Extract camera basis vectors from view matrix
    let right: vec3f = input.camera_matrix[0].xyz;
    let up: vec3f = input.camera_matrix[1].xyz;
    let forward: vec3f = -input.camera_matrix[2].xyz;

    // Extract camera position
    let camera_pos: vec3f = input.camera_matrix[3].xyz;

    // Calculate ray direction
    let ray_direction = normalize(
        forward + uv.x * right * aspect_ratio * input.fov_scale + uv.y * up * input.fov_scale
    );
    return Ray(camera_pos, ray_direction);
}

fn get_material(hit: Intersection, obj: Object) -> Material {
    switch obj.material_index {
        case 0u: {
            return Material(vec3f(0.0, 0.1, 1.0), 0.0, 0.0, 0.1, array(0,0));
        }
        case 1u: {
            return Material(vec3f(0.2, 0.2, 0.2), 1.0, 1.0, 1.0, array(0,0));
        }
        default: {
            return Material(vec3f(0.0, 0.0, 0.0), 0, 0, 0, array(0,0));
        }
    }
}

fn traceShadowRay(origin: vec3f, normal: vec3f, pixel_width: f32) -> f32 {
    let limit = 5.0; // under 1% of the light
    // Offset origin along normal to avoid self-intersection. The shadow can
    // read another level than the hit did. The voxels of both fit in a pixel,
    // unless both are the full resolution.
    let shadowOrigin = origin + normal * max(0.01, pixel_width);
    return exp(-trace_sun(shadowOrigin, pixel_width, limit));
}

fn applyFog(color: vec3f, distance: f32, rayDir: vec3f, fogDensity: f32) -> vec3f {
    let fogAmount = 1.0 - exp(-distance * fogDensity);
    // Blend between sky color and slight blue haze
    let skyFog = skyRadianceRGB(rayDir, false);
    let hazeTint = vec3f(0.7, 0.8, 1.0);  // Subtle blue
    let fogColor = mix(skyFog, skyFog * hazeTint, 0.3);
    return mix(color, fogColor, fogAmount);
}

fn computeColor(ray: Ray, hit: Intersection) -> vec3f {
    if hit.object_index < 0 {
        return skyRadianceRGB(ray.direction, true);
    }

    let obj = objects[hit.object_index];
    let material = get_material(hit, obj);
    let hitPoint = ray.origin + ray.direction * hit.distance;

    let albedo = mix(material.color, hit.paint.rgb, hit.paint.a);
    let metallic = material.metallic;
    let roughness = max(material.roughness, 0.04);  // Clamp to avoid division issues
    let ao = 1.0;  // Could come from material or SSAO later

    let n = hit.normal;
    let v = normalize(-ray.direction);
    let l = skyState.sunDirection;
    let h = normalize(v + l);
    let r = reflect(-v, n);

    let f0 = mix(vec3f(0.04), albedo, metallic);

    // Direct sun lighting
    let nDotL = max(dot(n, l), 0.0);
    var lo = vec3f(0.0);

    if nDotL > 0.0 {
        let shadow = traceShadowRay(hitPoint, n, hit.distance * input.pixel_radius);
        if shadow > 0.0 {
            let sunRadiance = sunIrradiance();

            let d = distributionGGX(n, h, roughness);
            let g = geometrySmith(n, v, l, roughness);
            let f = fresnelSchlick(max(dot(h, v), 0.0), f0);

            let numerator = d * g * f;
            let denominator = 4.0 * max(dot(n, v), 0.0) * nDotL + 0.0001;
            let specular = numerator / denominator;

            let kS = f;
            var kD = vec3f(1.0) - kS;
            kD *= 1.0 - metallic;

            lo = (kD * albedo / PI + specular) * sunRadiance * nDotL * shadow;
        }
    }

    // Ambient / environment lighting
    let f = fresnelSchlickRoughness(max(dot(n, v), 0.0001), f0, roughness);
    let kS = f;
    var kD = vec3f(1.0) - kS;
    kD *= 1.0 - metallic;

    // Diffuse irradiance from sky hemisphere
    let irradiance = skyIrradiance(n);
    let diffuse = irradiance * albedo / PI;

    // Specular reflection, sample sky in reflection direction.
    // For rough surfaces, we'd ideally blur/filter, but single sample works ok
    let prefilteredColor = skyRadianceRGB(r, true);
    
    // Approximate the BRDF integration (simplified - no LUT)
    // This is a rough approximation of the split-sum BRDF
    let nDotV = max(dot(n, v), 0.0);
    let envBRDF = vec2f(
        1.0 - roughness * 0.5,  // Approximate F scale
        roughness * 0.5         // Approximate F bias
    );
    let specular = prefilteredColor * (f * envBRDF.x + envBRDF.y);

    let ambient = (kD * diffuse + specular) * ao;

    var color = ambient + lo;
    if hit.distance > 10 {
        color = applyFog(color, hit.distance-10, ray.direction, 0.01);
    }
    return color;
}

// toneMapping implements ACES
fn toneMapping(color: vec3f) -> vec3f {
    let exposure = 0.05; // Tuneable
    let exposed = color * exposure;
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return (exposed * (a * exposed + b)) / (exposed * (c * exposed + d) + e);
}

// Camera rays and shadow rays have separate passes. In one shader they slow each
// other down.
@compute @workgroup_size(8, 8)
fn cameraMain(@builtin(global_invocation_id) global_id: vec3u) {
    let dims = textureDimensions(surface_output);
    if global_id.x >= dims.x || global_id.y >= dims.y { return; }

    let ray = generate_camera_ray(vec2f(global_id.xy) + 0.5, vec2f(dims));
    textureStore(surface_output, global_id.xy, pack_intersection(intersect_scene(ray)));
}

@compute @workgroup_size(8, 8)
fn shadeMain(@builtin(global_invocation_id) global_id: vec3u) {
    let dims = textureDimensions(output_texture);
    if global_id.x >= dims.x || global_id.y >= dims.y { return; }

    let ray = generate_camera_ray(vec2f(global_id.xy) + 0.5, vec2f(dims));
    let hit = unpack_intersection(textureLoad(surface_texture, global_id.xy, 0));
    var iterations = hit.iterations;

    var color = computeColor(ray, hit);

    // The fog in front of it. Where several overlap, the last one is in front.
    for (var i = 0i; i < i32(arrayLength(&objects)); i++) {
        let obj = objects[i];
        if (obj.object_type == OBJECT_TYPE_VDB && picovdb_grids[obj.type_index].kind == PICOVDB_KIND_DENSITY) {
            let fog = trace_fog(ray, obj, hit.distance, &iterations);
            color = fog.light + fog.transmittance * color;
        }
    }

    color = toneMapping(color);
    color = pow(color, vec3f(1.0 / 2.2));  // Gamma correction

    if input.debug_iterations == 1u {
        let heat = clamp(f32(iterations) / 128.0, 0.0, 1.0);
        color = vec3f(0.0, heat, 0.0);
    }
    textureStore(output_texture, global_id.xy, vec4f(color, 1.0));
}

// ============================================================================
// Fog
// ============================================================================

const FOG_ALBEDO = vec3f(0.95);
// A light is looked up each time that the fog hides this part of what is behind it.
const FOG_LIGHTS = 6u;
// Shadows in fog are soft, so they read a level with voxels up to this wide.
const FOG_SHADOW_WIDTH = 8.0;

struct Fog {
    light: vec3f,
    transmittance: f32, // the part of the light from behind that gets through
}

// The fog of an object, up to a distance.
fn trace_fog(world_ray: Ray, obj: Object, max_distance: f32, iterations: ptr<function, u32>) -> Fog {
    let along = (obj.transform * vec4f(world_ray.direction, 0.0)).xyz;
    let scale = length(along); // voxels per unit of the world
    let origin = (obj.transform * vec4f(world_ray.origin, 1.0)).xyz;
    var fog = picovdbFogStart(obj.type_index, PicoVDBRay(origin, 0.0, along / scale, max_distance * scale, 0.0, input.pixel_radius));

    // First find where to look up the light: where the fog starts, each time that
    // it covers another part of the view, and where it ends.
    var places: array<f32, FOG_LIGHTS + 1>;
    var count = 0u;
    var end = 0.0;
    var transmittance = 1.0;
    while (transmittance > 0.01 && picovdbFogNext(&fog)) {
        if (fog.density == 0.0) { continue; }
        if (count == 0u) {
            places[0] = fog.distance;
            count = 1u;
        }
        let loss = fog.density * obj.extinction / scale;
        let after = transmittance * exp(-loss * fog.length);
        for (; count < FOG_LIGHTS && after <= 1.0 - (f32(count) / f32(FOG_LIGHTS)); count++) {
            places[count] = fog.distance + (log(transmittance / (1.0 - (f32(count) / f32(FOG_LIGHTS)))) / loss);
        }
        transmittance = after;
        end = fog.distance + fog.length;
    }
    *iterations += fog.steps;
    if (count == 0u) { return Fog(vec3f(0.0), 1.0); }
    places[count] = end;

    // Then add them up, each by how much of the view is covered around it.
    var light = vec3f(0.0);
    var covered = 0.0;
    var before = vec3f(0.0);
    for (var i = 0u; i <= count; i++) {
        let distance = places[i] / scale;
        let here = fog_light(world_ray.origin + (world_ray.direction * distance), world_ray.direction, distance * input.pixel_radius);
        let now = select(f32(i) / f32(FOG_LIGHTS), 1.0 - transmittance, i == count);
        light += (before + here) * 0.5 * (now - covered);
        covered = now;
        before = here;
    }
    return Fog(light, transmittance);
}

// The light that fog at a point sends towards the camera.
fn fog_light(position: vec3f, direction: vec3f, pixel_width: f32) -> vec3f {
    // Light bounces many times in fog. Each bounce reaches deeper and forgets more
    // of where it came from, which three terms stand for.
    // See "Oz: The Great and Volumetric", Wrenninge et al. 2013.
    let depth = trace_sun(position, pixel_width, 12.0);
    let cos_angle = dot(direction, skyState.sunDirection);
    var sun = 0.0;
    var part = 1.0;
    for (var i = 0; i < 3; i++) {
        sun += part * exp(-depth * part) * fog_phase(cos_angle, 0.6 * part);
        part *= 0.5;
    }
    // The sky is the mean of all its sides. Less of it gets in deeper down. The sun
    // is high, so its depth stands for that, and some comes in from the sides.
    let sky = max(skyState.irradianceSH[0].xyz, vec3f(0.0)) / PI * max(exp(-depth * 0.25), 0.25);
    return FOG_ALBEDO * ((sunIrradiance() * sun) + sky);
}

// Henyey-Greenstein: how much light turns by an angle. g of 0 is the same all around, 1 is straight on.
fn fog_phase(cos_angle: f32, g: f32) -> f32 {
    return (1.0 - (g * g)) / (4.0 * PI * pow(1.0 + (g * g) - (2.0 * g * cos_angle), 1.5));
}

// ============================================================================
// PBR
// ============================================================================

const PI = 3.14159265359;

fn distributionGGX(n: vec3f, h: vec3f, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let nDotH = max(dot(n, h), 0.0);
    let nDotH2 = nDotH * nDotH;
    let num = a2;
    let denom = nDotH2 * (a2 - 1.0) + 1.0;
    return a2 / (PI * denom * denom);
}

fn geometrySchlickGGX(nDotV: f32, roughness: f32) -> f32 {
    let r = roughness + 1.0;
    let k = (r * r) / 8.0;
    return nDotV / (nDotV * (1.0 - k) + k);
}

fn geometrySmith(n: vec3f, v: vec3f, l: vec3f, roughness: f32) -> f32 {
    let nDotV = max(dot(n, v), 0.0);
    let nDotL = max(dot(n, l), 0.0);
    let ggx2 = geometrySchlickGGX(nDotV, roughness);
    let ggx1 = geometrySchlickGGX(nDotL, roughness);
    return ggx1 * ggx2;
}

fn fresnelSchlick(cosTheta: f32, f0: vec3f) -> vec3f {
  return f0 + (1.0 - f0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

fn fresnelSchlickRoughness(cosTheta: f32, f0: vec3f, roughness: f32) -> vec3f {
  return f0 + (max(vec3(1.0 - roughness), f0) - f0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

// http://holger.dammertz.org/stuff/notes_HammersleyOnHemisphere.html
// efficient VanDerCorpus calculation.
fn radicalInverseVdC(bits: u32) -> f32 {
  var result = bits;
  result = (bits << 16u) | (bits >> 16u);
  result = ((result & 0x55555555u) << 1u) | ((result & 0xAAAAAAAAu) >> 1u);
  result = ((result & 0x33333333u) << 2u) | ((result & 0xCCCCCCCCu) >> 2u);
  result = ((result & 0x0F0F0F0Fu) << 4u) | ((result & 0xF0F0F0F0u) >> 4u);
  result = ((result & 0x00FF00FFu) << 8u) | ((result & 0xFF00FF00u) >> 8u);
  return f32(result) * 2.3283064365386963e-10;
}

fn hammersley(i: u32, n: u32) -> vec2f {
  return vec2f(f32(i) / f32(n), radicalInverseVdC(i));
}

fn importanceSampleGGX(xi: vec2f, n: vec3f, roughness: f32) -> vec3f {
  let a = roughness * roughness;

  let phi = 2.0 * PI * xi.x;
  let cosTheta = sqrt((1.0 - xi.y) / (1.0 + (a * a - 1.0) * xi.y));
  let sinTheta = sqrt(1.0 - cosTheta * cosTheta);

  // from spherical coordinates to cartesian coordinates - halfway vector
  let h = vec3f(cos(phi) * sinTheta, sin(phi) * sinTheta, cosTheta);

  // from tangent-space H vector to world-space sample vector
  let up: vec3f = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0), abs(n.z) < 0.999);
  let tangent = normalize(cross(up, n));
  let bitangent = cross(n, tangent);

  let sampleVec = tangent * h.x + bitangent * h.y + n * h.z;
  return normalize(sampleVec);
}


// ============================================================================
// Sky Model
// ============================================================================
const CHANNEL_R = 0u;
const CHANNEL_G = 1u;
const CHANNEL_B = 2u;
const SOLAR_RADIUS_RADIANS = 0.004450589; // 0.255 degrees

struct SkyState {
    sunDirection: vec3<f32>,
    params: array<f32, 27>,
    skyRadiances: array<f32, 3>,
    solarRadiances: array<f32, 3>,
    // Cosine-convolved sky irradiance as SH-2 polynomial coefficients
    // (see demo/lib/sky_irradiance.ts). xyz = RGB, w unused.
    irradianceSH: array<vec4f, 9>,
}

fn radiance(theta: f32, gamma: f32, channel: u32, includeSun: bool) -> f32 {
    let r = skyState.skyRadiances[channel];
    let idx = 9u * channel;
    let p0 = skyState.params[idx + 0u];
    let p1 = skyState.params[idx + 1u];
    let p2 = skyState.params[idx + 2u];
    let p3 = skyState.params[idx + 3u];
    let p4 = skyState.params[idx + 4u];
    let p5 = skyState.params[idx + 5u];
    let p6 = skyState.params[idx + 6u];
    let p7 = skyState.params[idx + 7u];
    let p8 = skyState.params[idx + 8u];

    let cosGamma = cos(gamma);
    let cosGamma2 = cosGamma * cosGamma;
    let cosTheta = abs(cos(theta));

    let expM = exp(p4 * gamma);
    let rayM = cosGamma2;
    let mieMLhs = 1.0 + cosGamma2;
    let mieMRhs = pow(1.0 + p8 * p8 - 2.0 * p8 * cosGamma, 1.5f);
    let mieM = mieMLhs / mieMRhs;
    let zenith = sqrt(cosTheta);
    let radianceLhs = 1.0 + p0 * exp(p1 / (cosTheta + 0.01));
    let radianceRhs = p2 + p3 * expM + p5 * rayM + p6 * mieM + p7 * zenith;
    let radianceDist = radianceLhs * radianceRhs;

    let solarDiskRadius = gamma / SOLAR_RADIUS_RADIANS;
    let solarRadiance = select(0.0, skyState.solarRadiances[channel], includeSun && solarDiskRadius <= 1.0);

    return r * radianceDist + solarRadiance;
}

fn skyRadianceRGB(direction: vec3f, includeSun: bool) -> vec3f {
    let v = normalize(direction);
    let s = skyState.sunDirection;
    let theta = acos(clamp(v.y, -1.0, 1.0));
    let gamma = acos(clamp(dot(v, s), -1.0, 1.0));
    return vec3f(
        radiance(theta, gamma, CHANNEL_R, includeSun),
        radiance(theta, gamma, CHANNEL_G, includeSun),
        radiance(theta, gamma, CHANNEL_B, includeSun)
    );
}

fn sunIrradiance() -> vec3f {
    // Solar radiance * solid angle of sun disk
    let sunSolidAngle = PI * SOLAR_RADIUS_RADIANS * SOLAR_RADIUS_RADIANS;
    return vec3f(
        skyState.solarRadiances[0],
        skyState.solarRadiances[1],
        skyState.solarRadiances[2]
    ) * sunSolidAngle;
}

// Diffuse sky irradiance from SH-2 coefficients precomputed on the CPU
// (Ramamoorthi & Hanrahan polynomial form, sun disk excluded).
fn skyIrradiance(n: vec3f) -> vec3f {
    let e = skyState.irradianceSH[0].xyz
        + skyState.irradianceSH[1].xyz * n.y
        + skyState.irradianceSH[2].xyz * n.z
        + skyState.irradianceSH[3].xyz * n.x
        + skyState.irradianceSH[4].xyz * (n.x * n.y)
        + skyState.irradianceSH[5].xyz * (n.y * n.z)
        + skyState.irradianceSH[6].xyz * (3.0 * n.z * n.z - 1.0)
        + skyState.irradianceSH[7].xyz * (n.x * n.z)
        + skyState.irradianceSH[8].xyz * (n.x * n.x - n.y * n.y);
    return max(e, vec3f(0.0));
}
