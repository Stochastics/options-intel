// Technical-analysis overlays shared by every Lightweight Charts page:
// Ichimoku cloud, Fibonacci levels and an RSI strip above the volume bars.
let taState = null;

function taCloud() {
  let chart, series, points = [];
  const renderer = { draw(target) {
    target.useBitmapCoordinateSpace(({ context: ctx, horizontalPixelRatio: hr, verticalPixelRatio: vr }) => {
      const xy = points.map(p => ({ x: chart.timeScale().timeToCoordinate(p.time), a: series.priceToCoordinate(p.a), b: series.priceToCoordinate(p.b), up: p.a >= p.b }));
      for (let i = 1; i < xy.length; i++) {
        const p = xy[i - 1], q = xy[i];
        if ([p.x, q.x, p.a, p.b, q.a, q.b].some(v => v === null)) continue;
        ctx.fillStyle = q.up ? 'rgba(52, 211, 153, 0.13)' : 'rgba(248, 113, 113, 0.13)';
        ctx.beginPath();
        ctx.moveTo(p.x * hr, p.a * vr); ctx.lineTo(q.x * hr, q.a * vr);
        ctx.lineTo(q.x * hr, q.b * vr); ctx.lineTo(p.x * hr, p.b * vr);
        ctx.fill();
      }
    });
  } };
  const view = { zOrder: () => 'bottom', renderer: () => renderer };
  return {
    attached(p) { chart = p.chart; series = p.series; },
    updateAllViews() {},
    paneViews: () => [view],
    setPoints(next) { points = next; },
  };
}

function taRender(chart, candles, volume, cd, layers) {
  if (!taState) {
    const line = (color, extra) => chart.addLineSeries({ color, lineWidth: 1, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false, ...extra });
    taState = {
      cloud: taCloud(), fibs: [],
      tenkan: line('#22d3ee'), kijun: line('#f472b6'),
      senkou_a: line('rgba(52, 211, 153, 0.45)'), senkou_b: line('rgba(248, 113, 113, 0.45)'),
      rsi: line('#c084fc', { priceScaleId: 'rsi', lineWidth: 1.5, autoscaleInfoProvider: () => ({ priceRange: { minValue: 0, maxValue: 100 } }) }),
    };
    candles.attachPrimitive(taState.cloud);
    [30, 70].forEach(price => taState.rsi.createPriceLine({ price, color: 'rgba(192, 132, 252, 0.4)', lineWidth: 1, lineStyle: LightweightCharts.LineStyle.Dotted, axisLabelVisible: false, title: '' }));
  }
  const ichi = layers.ichimoku ? cd : {};
  ['tenkan', 'kijun', 'senkou_a', 'senkou_b'].forEach(k => taState[k].setData(ichi[k] || []));
  const b = new Map((ichi.senkou_b || []).map(p => [p.time, p.value]));
  taState.cloud.setPoints((ichi.senkou_a || []).filter(p => b.has(p.time)).map(p => ({ time: p.time, a: p.value, b: b.get(p.time) })));

  taState.fibs.forEach(l => candles.removePriceLine(l));
  taState.fibs = (layers.fib ? cd.fibs || [] : []).map(f => candles.createPriceLine({
    price: f.price, color: 'rgba(251, 191, 36, 0.55)', lineWidth: 1,
    lineStyle: LightweightCharts.LineStyle.Dotted, axisLabelVisible: false, title: 'Fib ' + f.label,
  }));

  const rsi = layers.rsi ? cd.rsi || [] : [];
  taState.rsi.setData(rsi);
  // Price on top, then the RSI strip, then volume.
  candles.priceScale().applyOptions({ scaleMargins: { top: 0.06, bottom: rsi.length ? 0.34 : 0.2 } });
  taState.rsi.priceScale().applyOptions({ scaleMargins: { top: 0.69, bottom: 0.16 } });
  volume.priceScale().applyOptions({ scaleMargins: { top: 0.86, bottom: 0 } });
}
