use crate::Result;

pub type Point = [f64; 2];

#[derive(Default)]
pub struct Plot {
    traces: Vec<Vec<Point>>,
    bounds: Point,
    window: Point,
}

impl Plot {
    pub fn load(&mut self, mut data: Vec<Vec<Point>>) -> Result<()> {
        let mut min = f64::INFINITY;
        let mut max = f64::NEG_INFINITY;
        for line in &mut data {
            if line.windows(2).any(|p| p[1][0] < p[0][0]) {
                if line.windows(2).all(|p| p[1][0] <= p[0][0]) {
                    line.reverse()
                } else {
                    return Err("The fast chart requires monotonic x values. Use Plotly for unsorted curves.".into());
                }
            }
            if let (Some(a), Some(b)) = (line.first(), line.last()) {
                min = min.min(a[0]);
                max = max.max(b[0]);
            }
        }
        if min > max {
            return Err("No data points to plot".into());
        }
        if max == min {
            min -= 0.5;
            max += 0.5;
        }
        self.traces = data;
        self.bounds = [min, max];
        self.window = self.bounds;
        Ok(())
    }
    pub fn set_range(&mut self, bounds: Point) {
        if bounds[0] < bounds[1] {
            self.bounds = bounds;
            self.window = bounds;
        }
    }
    pub fn navigate(&mut self, factor: f64, anchor: f64, shift: f64) -> Point {
        let [a, b] = self.bounds;
        let [lo, hi] = self.window;
        if factor <= 0. {
            self.window = self.bounds
        } else {
            let width = ((hi - lo) * factor).clamp((b - a) * 1e-7, b - a);
            let start = (lo + (hi - lo - width) * anchor + shift * (hi - lo))
                .max(a)
                .min(b - width);
            self.window = [start, start + width];
        }
        self.window
    }
    // Preserve both extrema and the order in which the curve reaches them.
    // Include endpoints of every bucket and a neighbour on either side for clipping.
    pub fn visible(&self, width: usize) -> Vec<Vec<usize>> {
        let [lo, hi] = self.window;
        let scale = width.max(1) as f64 / (hi - lo);
        self.traces
            .iter()
            .map(|line| {
                let mut i = line.partition_point(|p| p[0] < lo).saturating_sub(1);
                let end = (line.partition_point(|p| p[0] <= hi) + 1).min(line.len());
                let mut result = vec![];
                while i < end {
                    let col = ((line[i][0] - lo) * scale).floor();
                    let (mut min, mut max, first) = (i, i, i);
                    i += 1;
                    while i < end && ((line[i][0] - lo) * scale).floor() == col {
                        if line[i][1] < line[min][1] {
                            min = i
                        }
                        if line[i][1] > line[max][1] {
                            max = i
                        }
                        i += 1;
                    }
                    for j in [first, min.min(max), min.max(max), i - 1] {
                        if result.last() != Some(&j) {
                            result.push(j)
                        }
                    }
                }
                result
            })
            .collect()
    }
    pub fn nearest(&self, x: f64) -> Vec<Option<usize>> {
        self.traces
            .iter()
            .map(|line| {
                let i = line.partition_point(|p| p[0] < x);
                [i.saturating_sub(1), i]
                    .into_iter()
                    .filter(|&j| j < line.len())
                    .min_by(|&a, &b| (line[a][0] - x).abs().total_cmp(&(line[b][0] - x).abs()))
            })
            .collect()
    }
}
