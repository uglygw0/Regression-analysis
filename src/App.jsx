import React, { useState } from 'react';
import * as XLSX from 'xlsx';
import MLR from 'ml-regression-multivariate-linear';
import LogisticRegression from 'ml-logistic-regression';
import { Matrix } from 'ml-matrix';
import * as ss from 'simple-statistics';
import { Chart as ChartJS, LinearScale, PointElement, LineElement, Tooltip, Legend, Title, CategoryScale } from 'chart.js';
import { Scatter, Line } from 'react-chartjs-2';
import { Upload, BarChart2, Activity, CheckSquare, Square, TrendingUp, Filter, Clock, AlertCircle } from 'lucide-react';
import './index.css';

ChartJS.register(LinearScale, PointElement, LineElement, Tooltip, Legend, Title, CategoryScale);

function App() {
  const [analysisType, setAnalysisType] = useState('MLR'); // 'MLR', 'LOGISTIC', 'TIME_SERIES'
  const [data, setData] = useState(null);
  const [columns, setColumns] = useState([]);
  const [textColumns, setTextColumns] = useState([]);
  const [selectedX, setSelectedX] = useState([]);
  const [selectedY, setSelectedY] = useState('');
  const [trainRatio, setTrainRatio] = useState(66);
  const [results, setResults] = useState(null);
  const [filename, setFilename] = useState('');

  const handleFileUpload = (e) => {
    const file = e.target.files[0];
    if (!file) return;
    setFilename(file.name);

    const reader = new FileReader();
    reader.onload = (evt) => {
      const bstr = evt.target.result;
      const wb = XLSX.read(bstr, { type: 'binary' });
      const wsname = wb.SheetNames[0];
      const ws = wb.Sheets[wsname];
      const parsedData = XLSX.utils.sheet_to_json(ws);

      if (parsedData.length > 0) {
        const cols = Object.keys(parsedData[0]);
        setColumns(cols);

        const textCols = [];
        cols.forEach(col => {
          let hasText = false;
          for (let i = 0; i < parsedData.length; i++) {
            const val = parsedData[i][col];
            if (val !== undefined && val !== null && val !== '') {
              const strVal = String(val).replace(/,/g, '').trim();
              if (isNaN(Number(strVal)) && strVal !== '') {
                hasText = true;
                break;
              }
            }
          }
          if (hasText) {
            textCols.push(col);
          }
        });
        setTextColumns(textCols);

        setSelectedX([]);
        setSelectedY('');
        setData(parsedData);
        setResults(null);
      }
    };
    reader.readAsBinaryString(file);
  };

  const toggleX = (col) => {
    if (selectedX.includes(col)) {
      setSelectedX(selectedX.filter(c => c !== col));
    } else {
      setSelectedX([...selectedX, col]);
    }
  };

  const runAnalysis = () => {
    if (!data) return;
    if (analysisType === 'MLR' || analysisType === 'LOGISTIC') {
      if (selectedX.length === 0) {
        alert("독립변수(X)를 최소 하나 이상 선택해주세요.");
        return;
      }
    }
    if (!selectedY) {
      alert("종속변수(Y)를 선택해주세요.");
      return;
    }

    try {
        if (analysisType === 'MLR') {
            runMLR();
        } else if (analysisType === 'LOGISTIC') {
            runLogistic();
        } else if (analysisType === 'TIME_SERIES') {
            runTimeSeries();
        }
    } catch (e) {
        console.error(e);
        alert("분석 중 오류가 발생했습니다: " + e.message);
    }
  };

  const runMLR = () => {
    const validData = data.filter(r => {
      const strValY = String(r[selectedY] !== undefined ? r[selectedY] : '').replace(/,/g, '').trim();
      if (strValY === '' || isNaN(Number(strValY))) return false;
      for (let xCol of selectedX) {
        const strValX = String(r[xCol] !== undefined ? r[xCol] : '').replace(/,/g, '').trim();
        if (strValX === '' || isNaN(Number(strValX))) return false;
      }
      return true;
    }).map(r => {
      const xArr = selectedX.map(xCol => Number(String(r[xCol]).replace(/,/g, '').trim()));
      return { xRaw: xArr, y: Number(String(r[selectedY]).replace(/,/g, '').trim()) };
    });

    if (validData.length < selectedX.length + 2) {
      alert("유효한 숫자형 데이터가 부족합니다.");
      return;
    }

    const shuffled = [...validData].sort(() => 0.5 - Math.random());
    const trainSize = Math.floor(shuffled.length * (trainRatio / 100));
    const trainData = shuffled.slice(0, trainSize);
    const testData = shuffled.slice(trainSize);

    const trainXMatrix = trainData.map(p => p.xRaw);
    const trainYMatrix = trainData.map(p => [p.y]);

    const mlr = new MLR(trainXMatrix, trainYMatrix, { intercept: true });
    const mlrJson = mlr.toJSON();
    const modelWeights = mlrJson.weights.map(w => Array.isArray(w) ? w[0] : w);

    const predict = (xArr) => mlr.predict([xArr])[0];
    const evaluate = (dataset) => {
        if (dataset.length === 0) return { r2: 0, adjR2: 0 };
        const dMeanY = dataset.reduce((sum, p) => sum + p.y, 0) / dataset.length;
        let sse = 0, sst = 0;
        dataset.forEach(p => {
          const predY = predict(p.xRaw);
          sse += Math.pow(p.y - predY, 2);
          sst += Math.pow(p.y - dMeanY, 2);
        });
        
        // Handle constant Y or perfect fits with floating point awareness
        if (sst < 1e-12) return { r2: sse < 1e-12 ? 1 : 0, adjR2: sse < 1e-12 ? 1 : 0 };
        
        const r2 = Math.max(0, Math.min(1, 1 - (sse / sst)));
        let adjR2 = r2;
        if (dataset.length > selectedX.length + 1) {
          adjR2 = 1 - ((1 - r2) * (dataset.length - 1)) / (dataset.length - selectedX.length - 1);
        }
        return { r2, adjR2 };
    };

    const duplicateWarning = selectedX.includes(selectedY) ? "경고: 종속변수(Y)가 독립변수(X) 리스트에도 포함되어 있습니다. 이는 항상 100%의 상관관계를 만들며 분석 결과의 의미를 퇴색시킵니다." : null;
    
    // Check for near-zero coefficients that might indicate collinearity or useless variables
    const zeroCoeffs = modelWeights.slice(0, selectedX.length).filter(w => Math.abs(w) < 1e-8);
    const collinearityWarning = (zeroCoeffs.length > 0 && selectedX.length > 1) ? "알림: 일부 변수의 계수가 0에 가깝습니다. 이는 선택한 독립변수들끼리 서로 너무 비슷하거나(다중공선성), 해당 변수가 예측에 전혀 도움이 되지 않음을 나타낼 수 있습니다." : null;

    setResults({
        type: 'MLR',
        equation: buildMLREquation(modelWeights),
        train: evaluate(trainData),
        test: evaluate(testData),
        trainPoints: trainData.map(d => ({ predY: predict(d.xRaw), actualY: d.y })),
        testPoints: testData.map(d => ({ predY: predict(d.xRaw), actualY: d.y })),
        warnings: [duplicateWarning, collinearityWarning].filter(Boolean),
        interpretation: "계수가 양수(+)이면 독립변수가 증가할 때 종속변수도 증가함을 의미합니다. 결정계수(R²)가 100%에 가깝다면 모델이 데이터를 완벽하게 설명하지만, X와 Y에 동일한 변수가 들어갔거나 데이터가 부족하여 과적합(Overfitting) 되었을 가능성이 높습니다."
    });
  };

  const buildMLREquation = (weights) => {
    let eqStr = "Y = ";
    for (let i = 0; i < selectedX.length; i++) {
        eqStr += `${weights[i].toFixed(4)}(${selectedX[i]}) + `;
    }
    eqStr += weights[selectedX.length].toFixed(4);
    return eqStr;
  };

  const runLogistic = () => {
    const classMap = new Map();
    data.forEach(r => {
        const val = String(r[selectedY] ?? '');
        if (val.trim() === '') return;
        classMap.set(val, (classMap.get(val) || 0) + 1);
    });
    const sortedClasses = [...classMap.entries()].sort((a,b) => b[1] - a[1]);
    if (sortedClasses.length < 2) {
        alert("로지스틱 분석을 위해서는 종속변수(Y)에 최소 2가지 이상의 범주가 필요합니다.");
        return;
    }
    const class0 = sortedClasses[1][0];
    const class1 = sortedClasses[0][0];

    const validData = data.filter(r => {
        const val = String(r[selectedY] ?? '');
        if (val !== class0 && val !== class1) return false;
        for (let xCol of selectedX) {
            const strValX = String(r[xCol] || '').replace(/,/g, '').trim();
            if (strValX === '' || isNaN(Number(strValX))) return false;
        }
        return true;
    }).map(r => ({
        xRaw: selectedX.map(xCol => Number(String(r[xCol]).replace(/,/g, '').trim())),
        y: String(r[selectedY]) === class1 ? 1 : 0
    }));

    if (validData.length < 5) {
        alert("데이터가 너무 부족합니다.");
        return;
    }

    const shuffled = [...validData].sort(() => 0.5 - Math.random());
    const trainSize = Math.floor(shuffled.length * (trainRatio / 100));
    const trainData = shuffled.slice(0, trainSize);
    const testData = shuffled.slice(trainSize);

    const logreg = new LogisticRegression({ numSteps: 1000, learningRate: 0.1 });
    const X_train = new Matrix(trainData.map(d => d.xRaw));
    const Y_train = Matrix.columnVector(trainData.map(d => d.y));
    logreg.train(X_train, Y_train);

    const predict = (xArr) => {
        const result = logreg.predict(new Matrix([xArr]));
        return result[0];
    };

    const getAccuracy = (ds) => {
        if (ds.length === 0) return 0;
        const correct = ds.filter(d => predict(d.xRaw) === d.y).length;
        return correct / ds.length;
    };

    setResults({
        type: 'LOGISTIC',
        classNames: { 0: class0, 1: class1 },
        trainAccuracy: getAccuracy(trainData),
        testAccuracy: getAccuracy(testData),
        trainPoints: trainData.map((d, i) => ({ id: i, pred: predict(d.xRaw), actual: d.y })),
        testPoints: testData.map((d, i) => ({ id: i, pred: predict(d.xRaw), actual: d.y })),
        interpretation: `예측하려는 두 범주는 '${class0}'(0)와 '${class1}'(1)입니다. 분류 정확도가 높을수록 모델이 두 그룹을 잘 구분하고 있음을 의미합니다.`
    });
  };

  const runTimeSeries = () => {
    const validData = data.filter(r => {
        const yVal = String(r[selectedY] || '').replace(/,/g, '').trim();
        return yVal !== '' && !isNaN(Number(yVal));
    }).map((r, i) => ({
        x: i,
        y: Number(String(r[selectedY]).replace(/,/g, '').trim())
    }));

    if (validData.length < 5) {
        alert("시계열 분석을 위해 최소 5개 이상의 데이터 포인트가 필요합니다.");
        return;
    }

    const regressionLine = ss.linearRegression(validData.map(d => [d.x, d.y]));
    const f = ss.linearRegressionLine(regressionLine);
    
    const forecast = [];
    const lastIdx = validData[validData.length - 1].x;
    for(let i=1; i<=10; i++) {
        forecast.push({ x: lastIdx + i, y: f(lastIdx + i) });
    }

    setResults({
        type: 'TIME_SERIES',
        trendLine: { m: regressionLine.m, b: regressionLine.b },
        points: validData,
        forecast: forecast,
        interpretation: `데이터가 시간이 지남에 따라 어떻게 변하는지 보여줍니다. 기울기(${regressionLine.m.toFixed(4)})가 0보다 크면 상향 곡선을 그리며 성장하는 추세임을 알 수 있습니다.`
    });
  };

  const getChartData = () => {
    if (!results) return null;
    if (results.type === 'MLR') {
        const allPoints = [...results.trainPoints, ...results.testPoints];
        const minVal = Math.min(...allPoints.map(p => Math.min(p.predY, p.actualY)));
        const maxVal = Math.max(...allPoints.map(p => Math.max(p.predY, p.actualY)));
        const pad = (maxVal - minVal) * 0.05;
        const perfectLine = [{ x: minVal - pad, y: minVal - pad }, { x: maxVal + pad, y: maxVal + pad }];

        return {
            datasets: [
                { type: 'line', label: '완벽한 예측선', data: perfectLine, borderColor: '#4F46E5', borderDash: [5, 5], borderWidth: 2, fill: false, pointRadius: 0 },
                { type: 'scatter', label: '학습용 데이터 (Train)', data: results.trainPoints.map(p => ({ x: p.predY, y: p.actualY })), backgroundColor: 'rgba(59, 130, 246, 0.6)' },
                { type: 'scatter', label: '평가용 데이터 (Test)', data: results.testPoints.map(p => ({ x: p.predY, y: p.actualY })), backgroundColor: 'rgba(236, 72, 153, 0.6)' }
            ]
        };
    } else if (results.type === 'LOGISTIC') {
        const allPoints = [...results.trainPoints, ...results.testPoints];
        return {
            labels: allPoints.map((_, i) => i + 1),
            datasets: [
                { type: 'scatter', label: '실제값 (Actual)', data: allPoints.map((p, i) => ({ x: i + 1, y: p.actual })), backgroundColor: 'rgba(156, 163, 175, 0.4)', pointRadius: 6 },
                { type: 'scatter', label: '예측값 (Predicted)', data: allPoints.map((p, i) => ({ x: i + 1, y: p.pred })), backgroundColor: '#4F46E5', pointRadius: 4, pointStyle: 'rectRot' }
            ]
        };
    } else if (results.type === 'TIME_SERIES') {
        return {
            labels: [...results.points.map(p => p.x), ...results.forecast.map(p => p.x)],
            datasets: [
                { label: '실제 데이터', data: results.points.map(p => p.y), borderColor: '#4F46E5', backgroundColor: 'rgba(79, 70, 229, 0.1)', fill: true, tension: 0.1 },
                { label: '추세선', data: results.points.map(p => results.trendLine.m * p.x + results.trendLine.b), borderColor: 'rgba(156, 163, 175, 0.8)', borderDash: [5, 5], fill: false, pointRadius: 0 },
                { label: '예측(Forecast)', data: Array(results.points.length).fill(null).concat(results.forecast.map(p => p.y)), borderColor: '#EC4899', borderDash: [2, 2], pointRadius: 5 }
            ]
        };
    }
    return null;
  };

  return (
    <div className="app-container">
      <header>
        <h1>Regression Insight</h1>
        <p>복잡한 데이터에서 숨겨진 의미를 찾아보세요</p>
        
        <div className="analysis-tabs">
            <button className={`analysis-tab ${analysisType === 'MLR' ? 'active' : ''}`} onClick={() => {setAnalysisType('MLR'); setResults(null); setSelectedX([]); setSelectedY('');}}>
                <BarChart2 size={16} /> 다중 회귀 분석
            </button>
            <button className={`analysis-tab ${analysisType === 'LOGISTIC' ? 'active' : ''}`} onClick={() => {setAnalysisType('LOGISTIC'); setResults(null); setSelectedX([]); setSelectedY('');}}>
                <Filter size={16} /> 로지스틱 회귀
            </button>
            <button className={`analysis-tab ${analysisType === 'TIME_SERIES' ? 'active' : ''}`} onClick={() => {setAnalysisType('TIME_SERIES'); setResults(null); setSelectedX([]); setSelectedY('');}}>
                <Clock size={16} /> 시계열 기법
            </button>
        </div>
      </header>

      <div className="dashboard-grid">
        <aside className="panel">
          <h2><Activity size={20} /> 분석 설정</h2>

          <div className="form-group">
            <label>데이터 업로드 (Excel/CSV)</label>
            <label className="file-upload-box">
              <Upload size={24} style={{ marginBottom: '0.5rem', color: '#6B7280' }} />
              <div>{filename ? filename : '클릭하여 파일 업로드'}</div>
              <input type="file" accept=".xlsx, .xls, .csv" onChange={handleFileUpload} />
            </label>
          </div>

          {columns.length > 0 && (
            <>
              {analysisType !== 'TIME_SERIES' && (
                <div className="form-group">
                    <label>독립 변수 (원인, X)</label>
                    <div className="checkbox-list" style={{ maxHeight: '180px', overflowY: 'auto', border: '1px solid var(--border)', padding: '0.5rem', borderRadius: '0.5rem', background: '#fff' }}>
                    {columns.map(c => (
                        <div key={c} onClick={() => toggleX(c)} style={{ display: 'flex', alignItems: 'center', gap: '8px', cursor: 'pointer', padding: '4px 0' }}>
                            {selectedX.includes(c) ? <CheckSquare size={16} color="var(--primary)" /> : <Square size={16} color="#9CA3AF" />}
                            <span style={{ fontSize: '0.85rem' }}>{c} {textColumns.includes(c) && '(문자 포함)'}</span>
                        </div>
                    ))}
                    </div>
                </div>
              )}

              <div className="form-group">
                <label>종속 변수 (결과, Y)</label>
                <select value={selectedY} onChange={e => setSelectedY(e.target.value)}>
                    <option value="">-- 변수 선택 --</option>
                    {columns.map(c => <option key={c} value={c}>{c}</option>)}
                </select>
                {analysisType === 'LOGISTIC' && <p style={{fontSize:'0.75rem', color:'var(--text-light)', marginTop:'6px'}}>* 업로드된 데이터에서 가장 많은 두 범주를 자동 분석합니다.</p>}
              </div>

              {analysisType !== 'TIME_SERIES' && (
                <div className="form-group">
                    <div className="label-row">
                    <label>학습용 데이터 비중</label>
                    <span style={{ fontSize: '0.875rem', fontWeight: 600, color: 'var(--primary)' }}>{trainRatio}%</span>
                    </div>
                    <input type="range" min="10" max="90" value={trainRatio} onChange={e => setTrainRatio(Number(e.target.value))} />
                </div>
              )}

              <button className="btn-primary" onClick={runAnalysis}>
                {analysisType === 'MLR' ? '다중 회귀 분석 시작' : 
                 analysisType === 'LOGISTIC' ? '로지스틱 분석 시작' : '시계열 추세 분석 시작'}
              </button>
            </>
          )}
        </aside>

        <main className="panel">
          <h2><TrendingUp size={20} /> 분석 인사이트 리포트</h2>

          {!results ? (
            <div style={{ textAlign: 'center', padding: '5rem 2rem', color: '#6B7280' }}>
              <AlertCircle size={48} style={{ opacity: 0.15, marginBottom: '1.5rem' }} />
              <p style={{ fontSize: '1.1rem' }}>데이터를 불러오고 분석을 실행해 보세요.</p>
            </div>
          ) : (
            <>
              <div className="metrics-grid">
                {results.type === 'MLR' && (
                  <>
                    <div className="metric-card equation">
                        <h3>학습된 관계식 (Equation)</h3>
                        <div className="value" style={{fontSize: '1.1rem'}}>{results.equation}</div>
                    </div>
                    <div className="metric-card">
                        <h3>학습 세트 정확도</h3>
                        <div className="value">{(results.train.r2 * 100).toFixed(1)}%</div>
                    </div>
                    <div className="metric-card">
                        <h3>평가 세트 정확도</h3>
                        <div className="value">{(results.test.r2 * 100).toFixed(1)}%</div>
                    </div>
                  </>
                )}
                {results.type === 'LOGISTIC' && (
                   <>
                    <div className="metric-card equation">
                        <h3>분석 범주 (Classes)</h3>
                        <div className="value" style={{fontSize: '1.1rem'}}>0: {results.classNames[0]} ↔ 1: {results.classNames[1]}</div>
                    </div>
                    <div className="metric-card">
                        <h3>학습 분류 정확도</h3>
                        <div className="value">{(results.trainAccuracy * 100).toFixed(1)}%</div>
                    </div>
                    <div className="metric-card">
                        <h3>평가 분류 정확도</h3>
                        <div className="value">{(results.testAccuracy * 100).toFixed(1)}%</div>
                    </div>
                   </> 
                )}
                {results.type === 'TIME_SERIES' && (
                    <>
                        <div className="metric-card equation">
                            <h3>분석된 데이터 추세</h3>
                            <div className="value" style={{fontSize: '1.3rem'}}>{results.trendLine.m > 0 ? '전반적 상승 곡선 📈' : '전반적 하락 곡선 📉'}</div>
                        </div>
                        <div className="metric-card">
                            <h3>평균 변화 정도</h3>
                            <div className="value">{results.trendLine.m.toFixed(4)}</div>
                        </div>
                    </>
                )}
              </div>

              {results.warnings && results.warnings.length > 0 && (
                <div style={{ marginBottom: '1.5rem', padding: '1rem', background: '#FEF2F2', border: '1px solid #FCA5A5', borderRadius: '0.75rem', color: '#B91C1C', fontSize: '0.9rem' }}>
                    {results.warnings.map((w, i) => <div key={i} style={{ display: 'flex', gap: '8px', marginBottom: i < results.warnings.length - 1 ? '4px' : 0 }}>
                        <AlertCircle size={16} style={{ flexShrink: 0, marginTop: '2px' }} />
                        <span>{w}</span>
                    </div>)}
                </div>
              )}

              <div className="panel" style={{ background: 'linear-gradient(135deg, rgba(79, 70, 229, 0.08), rgba(236, 72, 153, 0.08))', marginBottom: '2.5rem', border: '1px solid rgba(79, 70, 229, 0.15)' }}>
                <h3 style={{ margin: '0 0 0.75rem 0', fontSize: '1rem', color: 'var(--primary)', fontWeight: 700 }}>📋 분석 결과 요약</h3>
                <p style={{ margin: 0, fontSize: '1rem', lineHeight: 1.7, color: '#334155' }}>{results.interpretation}</p>
              </div>

              <div className="chart-container">
                <div className="chart-title" style={{ marginBottom: '2rem' }}>
                    {results.type === 'MLR' ? '회귀 분석 성능 (예측 vs 실제)' : 
                     results.type === 'LOGISTIC' ? '분류 결과 시연' : '추세 분석 및 미래 예측 시각화'}
                </div>
                <div style={{ height: '420px' }}>
                    {results.type === 'TIME_SERIES' ? (
                        <Line data={getChartData()} options={{ 
                            responsive: true, 
                            maintainAspectRatio: false,
                            plugins: { legend: { position: 'bottom' } }
                        }} />
                    ) : (
                        <Scatter data={getChartData()} options={{ 
                            responsive: true, 
                            maintainAspectRatio: false,
                            plugins: { legend: { position: 'bottom' } },
                            scales: {
                                y: { 
                                    beginAtZero: results.type === 'LOGISTIC',
                                    ticks: results.type === 'LOGISTIC' ? {
                                        stepSize: 1,
                                        callback: function(value) {
                                            if (value === 0) return results.classNames[0];
                                            if (value === 1) return results.classNames[1];
                                            return value;
                                        }
                                    } : {}
                                }
                            }
                        }} />
                    )}
                </div>
              </div>
            </>
          )}
        </main>
      </div>
    </div>
  );
}

export default App;
