#ifndef PUMIPIC_TEST_SEARCH_REFERENCE_HPP
#define PUMIPIC_TEST_SEARCH_REFERENCE_HPP

#include <ppAssert.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

using Point = std::array<double,3>;
using Bary = std::array<long double,4>;
using Cell = std::array<Point,4>;

// Independent host oracle: pivoted elimination in long double. It deliberately
// uses neither Omega_h coordinate maps nor production intersection predicates.
inline Bary coordinates(const Cell& cell, const Point& point, int dim) {
  long double a[3][4]{};
  for (int r=0;r<dim;++r) {
    for (int c=0;c<dim;++c)
      a[r][c] = static_cast<long double>(cell[c+1][r])-cell[0][r];
    a[r][dim] = static_cast<long double>(point[r])-cell[0][r];
  }
  for (int c=0;c<dim;++c) {
    int pivot=c;
    for (int r=c+1;r<dim;++r) if (std::fabs(a[r][c])>std::fabs(a[pivot][c])) pivot=r;
    PS_ALWAYS_ASSERT(a[pivot][c]!=0);
    for (int k=c;k<=dim;++k) std::swap(a[c][k],a[pivot][k]);
    const auto divisor=a[c][c];
    for (int k=c;k<=dim;++k) a[c][k]/=divisor;
    for (int r=0;r<dim;++r) if (r!=c) {
      const auto multiplier=a[r][c];
      for (int k=c;k<=dim;++k) a[r][k]-=multiplier*a[c][k];
    }
  }
  Bary result{{1,0,0,0}};
  for (int c=0;c<dim;++c) { result[c+1]=a[c][dim]; result[0]-=result[c+1]; }
  return result;
}

inline bool contains(const Cell& cell, const Point& point, int dim) {
  const auto b=coordinates(cell,point,dim);
  for (int v=0;v<=dim;++v) if (b[v]<-1e-11L) return false;
  return true;
}

// Clip the segment against every simplex, merge the intervals, and return the
// first domain exit. This remains valid for nonconvex domains and re-entry.
inline long double first_exit(const std::vector<Cell>& cells, const Point& origin,
                       const Point& target, int dim) {
  std::vector<std::pair<long double,long double>> intervals;
  for (const auto& cell:cells) {
    const auto a=coordinates(cell,origin,dim), b=coordinates(cell,target,dim);
    long double lower=0,upper=1;
    bool intersects=true;
    for (int v=0;v<=dim;++v) {
      const auto slope=b[v]-a[v];
      if (slope==0) { if (a[v]<0) intersects=false; }
      else if (slope>0) lower=std::max(lower,-a[v]/slope);
      else upper=std::min(upper,-a[v]/slope);
    }
    if (intersects && upper>=lower) intervals.emplace_back(lower,upper);
  }
  std::sort(intervals.begin(),intervals.end());
  long double end=0;
  for (const auto& interval:intervals) {
    if (interval.first>end+1e-12L) break;
    end=std::max(end,interval.second);
  }
  return end;
}

#endif
