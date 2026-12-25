function predictTree(model, features) {
    const values = model.columns.map(name => features[name] == null ? NaN : Math.fround(features[name]));
    let sum = Math.fround(model.bias);
    for (const tree of model.trees) {
        let node = tree[0];
        while (Array.isArray(node)) {
            const [column, split, left, right, missingLeft] = node;
            const value = values[column];
            node = tree[Number.isNaN(value) ? (missingLeft ? left : right) : (value < Math.fround(split) ? left : right)];
        }
        sum = Math.fround(sum + Math.fround(node));
    }
    return model.logistic ? 1 / (1 + Math.exp(-sum)) : sum;
}

function forecast(data, zone, tick, step) {
    if (!Object.hasOwn(data.zones, zone) || ![1,2].includes(step) || !Number.isInteger(tick) || tick < 1200 || tick >= 1436) throw Error('超出实验范围');
    const area = data.zones[zone];
    const issued = tick - step + 1;
    const features = {zone:Number(zone), slot:tick % 48, weekday:(Math.floor(tick / 48) + 6) % 7};
    for (const lag of [step,step+1,step+2,48,336]) {
        if (tick - lag >= issued) throw Error('使用了发布时尚未结束的时段');
        const record = area.history[tick - lag];
        if (!record) throw Error('缺少历史输入');
        ['pickup','arrival','observed'].forEach((name, column) => {features[name+'_'+lag] = record[column];});
    }
    const estimate = name => predictTree(data.models[name+step],features);
    const pickup = estimate('pickup');
    const wait = estimate('wait');
    const scores = {historical:area.base[tick-1200][1] - area.tau,reg:wait - area.tau, flow:estimate('flow'),full:estimate('full')};
    const alarms = {};
    for (const row of data.scores) {
        if (row.horizon === step * 30) alarms[row.method] = scores[row.method] >= row.threshold;
    }
    return {issued,pickup,wait,scores,alarms};
}
