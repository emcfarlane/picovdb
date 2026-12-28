//! The picovdb library: grids, .pvdb files, edits, and the import of meshes and heights.

const picovdb = @import("picovdb.zig");
const file = @import("file.zig");

pub const Format = picovdb.Format;
pub const Kind = picovdb.Kind;
pub const Grid = picovdb.Grid;
pub const Root = picovdb.Root;
pub const Upper = picovdb.Upper;
pub const Lower = picovdb.Lower;
pub const Leaf = picovdb.Leaf;
pub const MaskWord = picovdb.MaskWord;
pub const UpperMask = picovdb.UpperMask;
pub const LowerMask = picovdb.LowerMask;
pub const LeafMask = picovdb.LeafMask;

pub const File = picovdb.File;
pub const Values = picovdb.Values;
pub const Builder = picovdb.Builder;
pub const Accessor = picovdb.Accessor;
pub const LEVEL_SET_HALF_WIDTH = picovdb.LEVEL_SET_HALF_WIDTH;
pub const NONE = picovdb.NONE;
pub const keyToCoord = picovdb.keyToCoord;
pub const slotOrigin = picovdb.slotOrigin;
pub const surfaceVoxels = picovdb.surfaceVoxels;

pub const Channel = picovdb.Channel;
pub const Voxels = picovdb.Voxels;
pub const Color = picovdb.Color;
pub const Tile = picovdb.Tile;
pub const Tiles = picovdb.Tiles;
pub const PAGE = picovdb.PAGE;
pub const formatSize = picovdb.formatSize;
pub const copyGrid = picovdb.copyGrid;

pub const model = @import("model.zig");
pub const Model = model.Model;
pub const Shape = model.Shape;
pub const Placement = model.Placement;
pub const Paint = model.Paint;
pub const fill = @import("fill.zig");
pub const Fill = fill.Fill;
pub const Saver = @import("saver.zig").Saver;
pub const ray = @import("ray.zig");
pub const closest = @import("closest.zig").closest;
pub const Jobs = @import("jobs.zig").Jobs;

pub const addLevels = @import("levels.zig").addLevels;

pub const Compression = file.Compression;
pub const encode = file.encode;
pub const decode = file.decode;

pub const stl = @import("stl.zig");
pub const mesh_to_grid = @import("mesh_to_grid.zig");
pub const heights = @import("heights.zig");
pub const Heights = heights.Heights;

test {
    @import("std").testing.refAllDecls(@This());
}
