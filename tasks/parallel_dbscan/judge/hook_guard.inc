// The judge's copy of the hook. It replaces the starter's stub in the judge's own build of the
// retained code and calls the submitted hook, which the judge links in as
// frontier_judge_connectivity_hook. The hook gets read-only what the retained border and cleanup
// stages read after it: the grids, isCoreGrid, the core markers, the parameters and the neighbour
// lists core detection filled. A filled list the hook changed is put back inside the timed call:
// with its old capacity, on the worker that core detection filled it on (so that the cleanup frees
// it as it would have), and with its old entries if the border stage iterates it. A change to
// anything else ends the run. Lists the hook fills itself are its own.
extern "C" GdLongDataType *frontier_judge_connectivity_hook(_seq<pointNd> *, DbscanParams *,
    Grids *, bool *, pair<PtLongDataType, intT *>);

const size_t FRONTIER_NOT_SAVED = ~(size_t)0;

struct FrontierGrid {
  NbrContainer *list;
  bool filled;
  const GdLongDataType *data;
  size_t size, capacity;
  size_t saved;  // offset of the saved entries, if the border stage iterates the list
  PtLongDataType start;
  GdPtLongDataType points;
};

GdLongDataType* ClusterCoreBCPGridParallelBucketingND(_seq<pointNd> *t_points, DbscanParams *t_params, Grids *t_grids, bool *isCoreGrid, pair<PtLongDataType, intT *> corePointMarkersGrid) {
  const GdLongDataType numGrids = t_grids->GetNumGrids();
  const PtLongDataType numPoints = t_points->n;
  intT *markers = corePointMarkersGrid.second;
  const DbscanParams params = *t_params;
  unsigned char gridsObject[sizeof(Grids)];
  memcpy(gridsObject, static_cast<void *>(t_grids), sizeof(Grids));
  FrontierGrid *grids = newA(FrontierGrid, numGrids + 1);
  PtLongDataType *order = newA(PtLongDataType, numPoints + 1);
  parallel_for (PtLongDataType p = 0; p < numPoints; ++p) order[p] = t_grids->GetPt(p);
  parallel_for (GdLongDataType g = 0; g < numGrids; ++g) {
    FrontierGrid &grid = grids[g];
    grid.list = t_grids->GetNbrVector(g);
    grid.filled = t_grids->HasFilledNbrVector(g);
    grid.data = grid.list->data();
    grid.size = grid.list->size();
    grid.capacity = grid.list->capacity();
    grid.saved = FRONTIER_NOT_SAVED;
    grid.start = t_grids->GetStartOffset(g);
    grid.points = t_grids->GetNumPts(g);
    // The border stage iterates the list of a grid with fewer than minPts points once for each
    // of its non-core points.
    if (!grid.filled || grid.points >= params.m_minPts) continue;
    for (PtLongDataType p = grid.start; p < grid.start + grid.points; ++p) {
      if (markers[order[p]] == 0) { grid.saved = 0; break; }
    }
  }
  size_t entries = 0;
  for (GdLongDataType g = 0; g < numGrids; ++g) {
    if (grids[g].saved != FRONTIER_NOT_SAVED) { grids[g].saved = entries; entries += grids[g].size; }
  }
  GdLongDataType *saved = newA(GdLongDataType, entries + 1);
  parallel_for (GdLongDataType g = 0; g < numGrids; ++g) {
    if (grids[g].saved != FRONTIER_NOT_SAVED && grids[g].size) {
      memcpy(saved + grids[g].saved, grids[g].data, grids[g].size * sizeof(GdLongDataType));
    }
  }
  bool *coreGrids = newA(bool, numGrids + 1);
  memcpy(coreGrids, isCoreGrid, numGrids * sizeof(bool));
  intT *coreMarkers = newA(intT, numPoints + 1);
  memcpy(coreMarkers, markers, numPoints * sizeof(intT));

  GdLongDataType *clusterIds = frontier_judge_connectivity_hook(t_points, t_params, t_grids, isCoreGrid, corePointMarkersGrid);

  bool changed = memcmp(gridsObject, static_cast<void *>(t_grids), sizeof(Grids)) != 0
      || memcmp(&params, t_params, sizeof(DbscanParams)) != 0
      || memcmp(coreGrids, isCoreGrid, numGrids * sizeof(bool)) != 0
      || memcmp(coreMarkers, markers, numPoints * sizeof(intT)) != 0;
  for (PtLongDataType p = 0; p < numPoints && !changed; ++p) changed = t_grids->GetPt(p) != order[p];
  for (GdLongDataType g = 0; g < numGrids && !changed; ++g) {
    changed = t_grids->GetNbrVector(g) != grids[g].list || t_grids->GetStartOffset(g) != grids[g].start
        || t_grids->GetNumPts(g) != grids[g].points;
  }
  if (changed) {
    std::cerr << "the connectivity hook changed its read-only input" << std::endl;
    _Exit(70);
  }
  // Core detection fills the lists in a parallel_for_1 loop over the grids.
  parallel_for_1 (GdLongDataType g = 0; g < numGrids; ++g) {
    const FrontierGrid &grid = grids[g];
    if (!grid.filled) continue;
    NbrContainer *v = grid.list;
    bool same = t_grids->HasFilledNbrVector(g) && v->data() == grid.data
        && v->size() == grid.size && v->capacity() == grid.capacity;
    if (same && grid.saved != FRONTIER_NOT_SAVED && grid.size) {
      same = memcmp(v->data(), saved + grid.saved, grid.size * sizeof(GdLongDataType)) == 0;
    }
    if (!same) {
      NbrContainer restored;
      restored.reserve(grid.capacity);
      if (grid.saved != FRONTIER_NOT_SAVED) {
        restored.assign(saved + grid.saved, saved + grid.saved + grid.size);
      }
      v->swap(restored);
      t_grids->MarkFilledNbrVector(g);
    }
  }
  free(coreMarkers);
  free(coreGrids);
  free(saved);
  free(order);
  free(grids);
  return clusterIds;
}
