import React, { useState } from 'react';
import { GoogleGenerativeAI } from "@google/generative-ai";
import * as XLSX from 'xlsx';
import MLR from 'ml-regression-multivariate-linear';
import LogisticRegression from 'ml-logistic-regression';
import { Matrix } from 'ml-matrix';
import * as ss from 'simple-statistics';
import { Chart as ChartJS, LinearScale, PointElement, LineElement, Tooltip, Legend, Title, CategoryScale } from 'chart.js';
import { Scatter, Line } from 'react-chartjs-2';
import { Upload, BarChart2, Activity, CheckSquare, Square, TrendingUp, Filter, Clock, AlertCircle, Cpu, Sparkles } from 'lucide-react';
import './index.css';

ChartJS.register(LinearScale, PointElement, LineElement, Tooltip, Legend, Title, CategoryScale);

// Initialize Gemini AI
const genAI = new GoogleGenerativeAI("AIzaSyAMnvmeEYb2MI8kCz6j9AyPeKobA7dha0k");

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
  const [isLoading, setIsLoading] = useState(false);
  const [predictionInputs, setPredictionInputs] = useState({});
  const [predictionResult, setPredictionResult] = useState(null);
  const [aiReport, setAiReport] = useState('');
  const [isAiLoading, setIsAiLoading] = useState(false);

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

    setIsLoading(true);
    setResults(null);
    setPredictionResult(null);
    setPredictionInputs({});

    // Small timeout for visual feedback
    setTimeout(() => {
        try {
            setAiReport(''); // Reset AI report on new analysis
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
        } finally {
            setIsLoading(false);
        }
    }, 500);
  };

  const generateAIInsight = async () => {
    if (!results) return;
    setIsAiLoading(true);
    setAiReport('');
    
    try {
        const apiKey = "AIzaSyAMnvmeEYb2MI8kCz6j9AyPeKobA7dha0k".trim();
        const genAI_local = new GoogleGenerativeAI(apiKey);
        const model = genAI_local.getGenerativeModel({ model: "gemini-2.5-flash" });
        
        let analysisData = "";
        if (results.type === 'MLR') {
            analysisData = `
                분석 유형: 다중 회귀 분석 (MLR)
                종속 변수(Y): ${selectedY}
                독립 변수(X): ${selectedX.join(', ')}
                결정계수(R²): Train ${(results.r2_train * 100).toFixed(1)}%, Test ${(results.r2_test * 100).toFixed(1)}%
                변수 영향력: ${results.importance.map(i => `${i.name}: ${i.coefficient.toFixed(4)}`).join(', ')}
            `;
        } else if (results.type === 'LOGISTIC') {
            analysisData = `
                분석 유형: 로지스틱 회귀 분석
                대상 범주: 0(${results.classNames[0]}), 1(${results.classNames[1]})
                예측 정확도: Train ${(results.trainAccuracy * 100).toFixed(1)}%, Test ${(results.testAccuracy * 100).toFixed(1)}%
                모델 해석: ${results.interpretation}
            `;
        } else if (results.type === 'TIME_SERIES') {
            analysisData = `
                분석 유형: 시계열 추세 분석 (Time Series Trend)
                대상 변수: ${selectedY}
                추세 기울기(Slope): ${results.trendLine.m.toFixed(4)}
                결정계수(R²): ${( (results.r2 || 0) * 100).toFixed(1)}%
            `;
        }

        const prompt = `
            당신은 데이터 분석 전문가이자 디지털 웰니스 서비스 기획자입니다.
            다음의 통계 분석 결과를 바탕으로 전문적이고 통찰력 있는 분석 보고서를 작성해 주세요.
            
            분석 결과:
            ${analysisData}
            
            보고서 포함 내용:
            1. 현재 데이터의 통계적 의미 (한국어로 전문적인 용어 사용)
            2. 디지털 웰니스 서비스 관점에서의 해석 및 인사이트
            3. 미래 예측 결과에 기반한 추천 조치 또는 비즈니스 전략
            
            태도: 신뢰감 있고 설득력 있게 작성해 주세요. 마크다운 형식을 사용하세요.
        `;

        const result = await model.generateContent(prompt);
        const response = await result.response;
        const text = response.text();
        
        setAiReport(text);
    } catch (e) {
        console.error("Gemini API Error:", e);
        setAiReport(`분석 리포트 생성 중 오류가 발생했습니다: ${e.message || '알 수 없는 오류'}.\n\n인터넷 연결을 확인하거나 잠시 후 다시 시도해 주세요.`);
    } finally {
        setIsAiLoading(false);
    }
  };
  const getSeededRandom = (seed) => {
    const x = Math.sin(seed++) * 10000;
    return x - Math.floor(x);
  };

  const shuffleWithSeed = (array, seed) => {
    const shuffled = [...array];
    for (let i = shuffled.length - 1; i > 0; i--) {
        const j = Math.floor(getSeededRandom(seed + i) * (i + 1));
        [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]];
    }
    return shuffled;
  };

  const runMLR = () => {
    const numericData = data.filter(r => {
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

    if (numericData.length < selectedX.length + 2) {
      alert("유효한 숫자형 데이터가 부족합니다.");
      return;
    }

    // Feature Scaling (Standardization: Z-score)
    const scalingStats = selectedX.map((_, i) => {
        const vals = numericData.map(d => d.xRaw[i]);
        const mean = vals.reduce((a, b) => a + b, 0) / vals.length;
        const std = Math.sqrt(vals.map(x => Math.pow(x - mean, 2)).reduce((a, b) => a + b, 0) / vals.length) || 1e-12;
        return { mean, std };
    });

    const processedData = numericData.map(d => ({
        ...d,
        xScaled: d.xRaw.map((val, i) => (val - scalingStats[i].mean) / scalingStats[i].std)
    }));

    // Deterministic Shuffle
    const shuffled = shuffleWithSeed(processedData, 12345);
    const trainSize = Math.floor(shuffled.length * (trainRatio / 100));
    const trainData = shuffled.slice(0, trainSize);
    const testData = shuffled.slice(trainSize);

    const trainXMatrix = trainData.map(p => p.xScaled);
    const trainYMatrix = trainData.map(p => [p.y]);

    const mlr = new MLR(trainXMatrix, trainYMatrix, { intercept: true });
    const weights = mlr.toJSON().weights.flat();

    const predict = (xRaw) => {
        const xScaled = xRaw.map((val, i) => (val - scalingStats[i].mean) / scalingStats[i].std);
        const result = mlr.predict([xScaled]);
        // ml-regression-multivariate-linear result is [[y1, y2...]]
        return Number(result[0][0]);
    };

    const evaluate = (dataset) => {
        if (dataset.length === 0) return { r2: 0 };
        const dMeanY = dataset.reduce((sum, p) => sum + p.y, 0) / dataset.length;
        let sse = 0, sst = 0;
        dataset.forEach(p => {
          const predY = predict(p.xRaw);
          sse += Math.pow(p.y - predY, 2);
          sst += Math.pow(p.y - dMeanY, 2);
        });
        if (sst < 1e-12) return { r2: sse < 1e-12 ? 1 : 0 };
        return { r2: Math.max(0, Math.min(1, 1 - (sse / sst))) };
    };

    const duplicateWarning = selectedX.includes(selectedY) ? "경고: 종속변수(Y)가 독립변수(X) 리스트에도 포함되어 있습니다." : null;
    
    // Sort features by absolute standardized coefficient to show importance
    const importance = selectedX.map((name, i) => ({
        name,
        coefficient: weights[i],
        absCoeff: Math.abs(weights[i])
    })).sort((a, b) => b.absCoeff - a.absCoeff);

    setResults({
        type: 'MLR',
        equation: buildMLREquation(weights, scalingStats),
        trainPoints: trainData.map(d => ({ predY: predict(d.xRaw), actualY: d.y })),
        testPoints: testData.map(d => ({ predY: predict(d.xRaw), actualY: d.y })),
        r2_train: evaluate(trainData).r2,
        r2_test: evaluate(testData).r2,
        importance,
        warnings: [duplicateWarning].filter(Boolean),
        scalingStats,
        predictFn: predict,
        interpretation: "계수가 양수(+)이면 해당 변수가 증가할 때 결과값도 증가함을 의미하며, 음수(-)이면 반대를 의미합니다. 계수의 절대값이 클수록 결과에 미치는 영향력이 큽니다."
    });
  };

  const buildMLREquation = (weights, stats) => {
    // We show the equation in terms of RAW variables to be user-friendly, 
    // but the weights are for SCALED variables. Let's convert back to raw coefficients:
    // Y = w_0 * (x_0 - m_0)/s_0 + ... + intercept
    // Y = (w_0/s_0)*x_0 + ... + (intercept - w_0*m_0/s_0 - ...)
    let intercept = weights[weights.length - 1];
    const rawCoeffs = [];
    for (let i = 0; i < selectedX.length; i++) {
        const w = weights[i];
        const s = stats[i].std;
        const m = stats[i].mean;
        rawCoeffs.push(w / s);
        intercept -= (w * m / s);
    }

    let eqStr = `${selectedY} = `;
    rawCoeffs.forEach((c, i) => {
        eqStr += `${c.toFixed(3)}*(${selectedX[i]}) ${i < rawCoeffs.length - 1 ? '+ ' : ''}`;
    });
    eqStr += `${intercept >= 0 ? '+ ' : '- '}${Math.abs(intercept).toFixed(3)}`;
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

    const numericData = data.filter(r => {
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

    if (numericData.length < 5) {
        alert("데이터가 너무 부족합니다.");
        return;
    }

    // Scaling for Logistic Regression (Converges much better)
    const scalingStats = selectedX.map((_, i) => {
        const vals = numericData.map(d => d.xRaw[i]);
        const mean = vals.reduce((a, b) => a + b, 0) / vals.length;
        const std = Math.sqrt(vals.map(x => Math.pow(x - mean, 2)).reduce((a, b) => a + b, 0) / vals.length) || 1e-12;
        return { mean, std };
    });

    const processedData = numericData.map(d => ({
        ...d,
        xScaled: d.xRaw.map((val, i) => (val - scalingStats[i].mean) / scalingStats[i].std)
    }));

    const shuffled = shuffleWithSeed(processedData, 54321);
    const trainSize = Math.floor(shuffled.length * (trainRatio / 100));
    const trainData = shuffled.slice(0, trainSize);
    const testData = shuffled.slice(trainSize);

    // LogisticRegression library usually expects Matrix and ColumnVector
    const logreg = new LogisticRegression({ numSteps: 1500, learningRate: 0.1 });
    const X_train = new Matrix(trainData.map(d => d.xScaled));
    const Y_train = Matrix.columnVector(trainData.map(d => d.y));
    
    // Check for weight initialization or library specific handling if needed
    logreg.train(X_train, Y_train);

    const predict = (xRaw) => {
        const xScaled = xRaw.map((val, i) => (val - scalingStats[i].mean) / scalingStats[i].std);
        const result = logreg.predict(new Matrix([xScaled]));
        return Number(result[0]); // Returns class 0 or 1 as number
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
        predictFn: predict,
        scalingStats,
        interpretation: `예측하려는 두 범주는 '${class0}'(0)와 '${class1}'(1)이며, ${class1}을(를) 더 긍정적인 결과(1)로 정의하여 분석했습니다.`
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

    const r2 = ss.rSquared(validData.map(d => [d.x, d.y]), f);
    setResults({
        type: 'TIME_SERIES',
        trendLine: { m: regressionLine.m, b: regressionLine.b },
        points: validData,
        forecast: forecast,
        r2: r2,
        interpretation: `데이터가 시간이 지남에 따라 어떻게 변하는지 보여줍니다. 기울기(${regressionLine.m.toFixed(4)})가 0보다 크면 상향 곡선을 그리며 성장하는 추세임을 알 수 있습니다.`
    });
  };

  const getChartData = () => {
    if (!results) return null;
    if (results.type === 'MLR') {
        const allPoints = [...results.trainPoints, ...results.testPoints].filter(p => !isNaN(p.predY) && !isNaN(p.actualY));
        if (allPoints.length === 0) return { datasets: [] };
        
        const minVal = Math.min(...allPoints.map(p => Math.min(p.predY, p.actualY)));
        const maxVal = Math.max(...allPoints.map(p => Math.max(p.predY, p.actualY)));
        const range = maxVal - minVal;
        const pad = range > 0 ? range * 0.1 : 1;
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
                        <div className="value" style={{fontSize: '0.9rem', wordBreak: 'break-all'}}>{results.equation}</div>
                    </div>
                    <div className="metric-card">
                        <h3>학습 세트 결정계수 (R²)</h3>
                        <div className="value">{(results.r2_train * 100).toFixed(1)}%</div>
                    </div>
                    <div className="metric-card">
                        <h3>평가 세트 결정계수 (R²)</h3>
                        <div className="value">{(results.r2_test * 100).toFixed(1)}%</div>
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

              {results.importance && (
                <div style={{ marginBottom: '2.5rem' }}>
                    <h3 style={{ fontSize: '1.1rem', marginBottom: '1rem', display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                        <BarChart2 size={20} color="var(--primary)" /> 변수별 영향력 (Importance)
                    </h3>
                    <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
                        {results.importance.map((item, idx) => (
                            <div key={item.name} style={{ display: 'flex', alignItems: 'center', gap: '15px' }}>
                                <div style={{ minWidth: '120px', fontSize: '0.9rem', fontWeight: 600, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{item.name}</div>
                                <div style={{ flex: 1, height: '8px', background: '#F1F5F9', borderRadius: '4px', position: 'relative' }}>
                                    <div style={{ 
                                        position: 'absolute', 
                                        left: '0', 
                                        width: `${Math.min(100, (item.absCoeff / results.importance[0].absCoeff) * 100)}%`, 
                                        height: '100%', 
                                        background: item.coefficient > 0 ? 'linear-gradient(to right, #4F46E5, #818CF8)' : 'linear-gradient(to right, #EF4444, #F87171)',
                                        borderRadius: '4px'
                                    }} />
                                </div>
                                <div style={{ minWidth: '60px', fontSize: '0.85rem', textAlign: 'right', fontWeight: 700, color: item.coefficient > 0 ? '#4F46E5' : '#EF4444' }}>
                                    {item.coefficient > 0 ? '+' : ''}{item.coefficient.toFixed(3)}
                                </div>
                            </div>
                        ))}
                    </div>
                    <p style={{ fontSize: '0.8rem', color: 'var(--text-light)', marginTop: '12px' }}>* 표준화된 계수(Standardized Coefficients) 기준입니다. 절대값이 클수록 영향력이 큽니다.</p>
                </div>
              )}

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
                            plugins: { 
                                legend: { position: 'bottom' },
                                tooltip: {
                                    callbacks: {
                                        label: (context) => {
                                            if (results.type === 'MLR') {
                                                return `예측: ${context.parsed.x.toFixed(2)}, 실제: ${context.parsed.y.toFixed(2)}`;
                                            }
                                            return context.label;
                                        }
                                    }
                                }
                            },
                            scales: {
                                x: {
                                    title: { display: true, text: results.type === 'MLR' ? '예측값 (Predicted)' : '인덱스' }
                                },
                                y: { 
                                    title: { display: true, text: results.type === 'MLR' ? '실제값 (Actual)' : '데이터' },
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

              {/* AI Insight Section */}
              <div className="ai-insight-panel">
                <div className="ai-header">
                  <Cpu size={28} />
                  <h3>AI 심층 분석 리포트</h3>
                  {isAiLoading && <Sparkles size={20} className="animate-pulse" />}
                </div>

                {!aiReport && !isAiLoading ? (
                  <div style={{ textAlign: 'center', padding: '20px 0' }}>
                    <button className="btn-ai" onClick={generateAIInsight}>
                      <Sparkles size={18} /> AI 분석 시작하기
                    </button>
                    <p style={{ margin: 0, opacity: 0.8, fontSize: '0.9rem' }}>
                      회귀 결과를 바탕으로 AI 시니어 전문가가 심층 인사이트를 도출합니다.
                    </p>
                  </div>
                ) : isAiLoading ? (
                  <div className="ai-content">
                    데이터 패턴을 다각도로 분석 중입니다...
                    <span className="typing-cursor"></span>
                  </div>
                ) : (
                  <div className="ai-content fade-in">
                    {aiReport}
                  </div>
                )}
              </div>

              {results.predictFn && (
                  <div className="panel simulator" style={{ marginTop: '2.5rem' }}>
                    <div className="simulator-header">
                        <h3><Activity size={18} /> 실시간 예측 시뮬레이터</h3>
                        <p>학습된 모델을 사용하여 새로운 데이터의 결과를 예측해 보세요.</p>
                    </div>
                    
                    <div className="simulator-grid">
                        <div className="input-fields">
                            {selectedX.map((col, idx) => (
                                <div key={col} className="form-group sm">
                                    <label title={col}>{col} 값 입력</label>
                                    <input 
                                        type="number" 
                                        placeholder={`${results.scalingStats[idx].mean.toFixed(2)} (평균값)`}
                                        value={predictionInputs[col] || ''} 
                                        onChange={e => setPredictionInputs({...predictionInputs, [col]: e.target.value})}
                                    />
                                </div>
                            ))}
                            <button className="btn-primary" onClick={() => {
                                const inputs = selectedX.map(col => Number(predictionInputs[col] || results.scalingStats[selectedX.indexOf(col)].mean));
                                setPredictionResult(results.predictFn(inputs));
                            }}>예측하기</button>
                        </div>
                        
                        <div className="simulator-box">
                            <div className="box-label">예측 결과 ({selectedY})</div>
                            <div className="box-value">
                                {predictionResult !== null ? (
                                    results.type === 'LOGISTIC' ? (
                                        <div style={{color: 'var(--primary)'}}>
                                            {predictionResult === 1 ? results.classNames[1] : results.classNames[0]}
                                        </div>
                                    ) : (
                                        <div style={{color: 'var(--primary)'}}>{predictionResult.toFixed(4)}</div>
                                    )
                                ) : (
                                    <div style={{color: '#94A3B8', fontSize: '1rem'}}>값을 입력하고 버튼을 누르세요</div>
                                )}
                            </div>
                        </div>
                    </div>
                  </div>
              )}
            </>
          )}
        </main>
      </div>

      {isLoading && (
        <div className="loading-overlay">
          <div className="spinner"></div>
          <p>데이터 분석 중...</p>
        </div>
      )}
    </div>
  );
}

export default App;
