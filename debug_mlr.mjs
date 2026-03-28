import MLR from 'ml-regression-multivariate-linear';

const x = [[1, 10], [2, 20], [3, 30], [4, 40]];
const y = [[11], [22], [33], [44]]; // y = 1*x1 + 1*x2 = 1*x1 + 0.5*x2? 
// 1+10=11, 2+20=22. So y = 1*x1 + 1*x2? Or y=1.1*x2?
const mlr = new MLR(x, y, { intercept: true });
console.log('Weights (2 collinear features):', mlr.toJSON().weights);

const x3 = [[1, 5], [2, 6], [3, 7], [4, 8]];
const y3 = [[15], [18], [21], [24]]; // y = 3*x1 + 12 (since x2 = x1+4)
const mlr3 = new MLR(x3, y3, { intercept: true });
console.log('Weights (2 correlation features):', mlr3.toJSON().weights);
