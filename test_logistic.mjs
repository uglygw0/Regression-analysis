import LogisticRegression from 'ml-logistic-regression';
import { Matrix } from 'ml-matrix';

const X = new Matrix([[1, 2], [2, 1], [1, 1], [0, 0]]);
const Y = Matrix.columnVector([1, 1, 0, 0]);

const logreg = new LogisticRegression({ numSteps: 1000, learningRate: 0.1 });
logreg.train(X, Y);

// predict expects a Matrix or 2D array, and returns a 1D array of results.
console.log('Prediction for [1, 2]:', logreg.predict(new Matrix([[1, 2]])));
console.log('Prediction for [0, 0]:', logreg.predict(new Matrix([[0, 0]])));
