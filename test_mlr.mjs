import MLR from 'ml-regression-multivariate-linear';
const x = [[1, 2], [2, 1], [3, 4], [4, 3]];
const y = [[3], [3], [7], [7]];
const mlr = new MLR(x, y);
console.log(mlr.toJSON().weights);
