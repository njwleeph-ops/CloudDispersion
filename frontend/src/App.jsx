import React, { useState, useEffect } from 'react';
import Plot from 'react-plotly.js';
import { checkHealth, runSimulation } from './api';
import './App.css';

// =============================================================================
// Main App Component
// =============================================================================

function App() {
    const [params, setParams] = useState({
        n_fragments: 100,
        origin_z: 10000,
        speed_mean: 500,
        speed_std: 50,
        cone_angle: 15,
        direction_x: 0.2,
        direction_y: 0,
        direction_z: -0.98,
        mass_mean: 0.1,
        mass_std: 0.05,
        atmosphere: 'exponential',
        max_time: 300
    });

    const [results, setResults] = useState(null);
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState(null);
    const [activeTab, setActiveTab] = useState('trajectories');

    useEffect(() => {
        checkHealth().catch(() => {
            setError('Backend not connected. Start the Flask server on port 5000.');
        });
    }, []);

    const handleRun = async () => {
        setLoading(true);
        setError(null);

        try {
            const data = await runSimulation(params);
            setResults(data);
        } catch (err) {
            setError(err.message);
        } finally {
            setLoading(false);
        }
    };

    const handleParamChange = (key, value) => {
        setParams(prev => ({ ...prev, [key]: value }));
    };

    return (
        <div className="app">
            <header>
                <h1>Fragment Cloud Dispersion Simulator</h1>
                <p className="subtitle">Monte Carlo trajectory propagation with atmospheric drag</p>
            </header>

            {error && (
                <div className="error-banner">
                    <span className="error-icon">⚠</span>
                    <span>{error}</span>
                    <button onClick={() => setError(null)}>×</button>
                </div>
            )}

            <div className="main-content">
                <Controls
                    params={params}
                    onChange={handleParamChange}
                    onRun={handleRun}
                    loading={loading}
                />

                <div className="results-panel">
                    {results && (
                        <>
                            <Summary results={results} />

                            <div className="tabs">
                                <button
                                    className={activeTab === 'trajectories' ? 'active' : ''}
                                    onClick={() => setActiveTab('trajectories')}
                                >
                                    3D Trajectories
                                </button>
                                <button
                                    className={activeTab === 'statistics' ? 'active' : ''}
                                    onClick={() => setActiveTab('statistics')}
                                >
                                    Statistics
                                </button>
                                <button
                                    className={activeTab === 'hitprob' ? 'active' : ''}
                                    onClick={() => setActiveTab('hitprob')}
                                >
                                    Hit Probability
                                </button>
                            </div>

                            <div className="plots">
                                {activeTab === 'trajectories' && <TrajectoryPlot3D results={results} />}
                                {activeTab === 'statistics' && <StatisticsPlots results={results} />}
                                {activeTab === 'hitprob' && <HitProbabilityPlot results={results} />}
                            </div>
                        </>
                    )}

                    {!results && (
                        <div className="no-data">
                            Configure parameters and click Run Simulation
                        </div>
                    )}
                </div>
            </div>
        </div>
    );
}


// =============================================================================
// Controls Component
// =============================================================================

function Controls({ params, onChange, onRun, loading }) {
    return (
        <div className="controls">
            <div className="control-section">
                <h3>Simulation</h3>
                <div className="control-group">
                    <label>
                        Fragments (N)
                        <input
                            type="number"
                            value={params.n_fragments}
                            onChange={e => onChange('n_fragments', parseInt(e.target.value) || 100)}
                            min={10}
                            max={5000}
                        />
                    </label>
                    <label>
                        Origin Altitude (m)
                        <input
                            type="number"
                            value={params.origin_z}
                            onChange={e => onChange('origin_z', parseFloat(e.target.value) || 10000)}
                            min={1000}
                            max={100000}
                        />
                    </label>
                    <label>
                        Max Time (s)
                        <input
                            type="number"
                            value={params.max_time}
                            onChange={e => onChange('max_time', parseFloat(e.target.value) || 300)}
                            min={10}
                            max={1000}
                        />
                    </label>
                </div>
            </div>

            <div className="control-section">
                <h3>Velocity Distribution</h3>
                <div className="control-group">
                    <label>
                        Speed Mean (m/s)
                        <input
                            type="number"
                            value={params.speed_mean}
                            onChange={e => onChange('speed_mean', parseFloat(e.target.value) || 500)}
                            min={10}
                            max={5000}
                        />
                    </label>
                    <label>
                        Speed Std (m/s)
                        <input
                            type="number"
                            value={params.speed_std}
                            onChange={e => onChange('speed_std', parseFloat(e.target.value) || 50)}
                            min={0}
                            max={500}
                        />
                    </label>
                    <label>
                        Cone Angle (°)
                        <input
                            type="number"
                            value={params.cone_angle}
                            onChange={e => onChange('cone_angle', parseFloat(e.target.value) || 15)}
                            min={0}
                            max={90}
                        />
                    </label>
                </div>
            </div>

            <div className="control-section">
                <h3>Direction Vector</h3>
                <div className="control-group direction-inputs">
                    <label>
                        X
                        <input
                            type="number"
                            value={params.direction_x}
                            onChange={e => onChange('direction_x', parseFloat(e.target.value) || 0)}
                            step={0.1}
                            min={-1}
                            max={1}
                        />
                    </label>
                    <label>
                        Y
                        <input
                            type="number"
                            value={params.direction_y}
                            onChange={e => onChange('direction_y', parseFloat(e.target.value) || 0)}
                            step={0.1}
                            min={-1}
                            max={1}
                        />
                    </label>
                    <label>
                        Z
                        <input
                            type="number"
                            value={params.direction_z}
                            onChange={e => onChange('direction_z', parseFloat(e.target.value) || 0)}
                            step={0.1}
                            min={-1}
                            max={1}
                        />
                    </label>
                </div>
            </div>

            <div className="control-section">
                <h3>Mass Distribution</h3>
                <div className="control-group">
                    <label>
                        Mass Mean (kg)
                        <input
                            type="number"
                            value={params.mass_mean}
                            onChange={e => onChange('mass_mean', parseFloat(e.target.value) || 0.1)}
                            step={0.01}
                            min={0.001}
                            max={10}
                        />
                    </label>
                    <label>
                        Mass Std (kg)
                        <input
                            type="number"
                            value={params.mass_std}
                            onChange={e => onChange('mass_std', parseFloat(e.target.value) || 0.05)}
                            step={0.01}
                            min={0}
                            max={5}
                        />
                    </label>
                </div>
            </div>

            <div className="control-section">
                <h3>Atmosphere</h3>
                <div className="control-group">
                    <label>
                        Model
                        <select
                            value={params.atmosphere}
                            onChange={e => onChange('atmosphere', e.target.value)}
                        >
                            <option value="exponential">Exponential</option>
                            <option value="standard1976">US Standard 1976</option>
                        </select>
                    </label>
                </div>
            </div>

            <button className="run-button" onClick={onRun} disabled={loading}>
                {loading ? 'Simulating...' : 'Run Simulation'}
            </button>
        </div>
    );
}


// =============================================================================
// Summary Component
// =============================================================================

function Summary({ results }) {
    const { summary, timing, config } = results;

    return (
        <div className="summary">
            <div className="summary-item">
                <span className="label">Fragments</span>
                <span className="value">{config.n_fragments}</span>
            </div>
            <div className="summary-item">
                <span className="label">Impacted</span>
                <span className="value">{summary.n_impacted}</span>
            </div>
            <div className="summary-item">
                <span className="label">Active</span>
                <span className="value">{summary.n_active}</span>
            </div>
            <div className="summary-item">
                <span className="label">Time</span>
                <span className="value">{timing.elapsed_seconds.toFixed(2)}s</span>
            </div>
            <div className="summary-item">
                <span className="label">Rate</span>
                <span className="value">{timing.fragments_per_second.toFixed(0)}/s</span>
            </div>
        </div>
    );
}


// =============================================================================
// 3D Trajectory Plot
// =============================================================================

function TrajectoryPlot3D({ results }) {
    if (!results.trajectories || results.trajectories.length === 0) {
        return <div className="no-data">No trajectory data available</div>;
    }

    const traces = results.trajectories.slice(0, 200).map((traj, i) => ({
        x: traj.trajectory.x,
        y: traj.trajectory.y,
        z: traj.trajectory.z,
        type: 'scatter3d',
        mode: 'lines',
        line: { width: 2, color: traj.trajectory.z, colorscale: 'Viridis' },
        opacity: 0.7,
        showlegend: false,
        hovertemplate: 'x: %{x:.0f}m<br>y: %{y:.0f}m<br>z: %{z:.0f}m<extra></extra>'
    }));

    // Origin marker (red)
    const origin = results.config.origin;
    traces.push({
        x: [origin[0]], y: [origin[1]], z: [origin[2]],
        type: 'scatter3d',
        mode: 'markers',
        marker: { size: 8, color: 'red', symbol: 'diamond' },
        name: 'Origin',
        showlegend: true
    });

    // Impact centroid marker (cyan) - if available
    const hitProb = results.hit_probabilities;
    if (hitProb && hitProb.target_centroid) {
        traces.push({
            x: [hitProb.target_centroid[0]],
            y: [hitProb.target_centroid[1]],
            z: [0],
            type: 'scatter3d',
            mode: 'markers',
            marker: { size: 10, color: 'cyan', symbol: 'x' },
            name: 'Impact Centroid',
            showlegend: true
        });
    }

    // Compute ground plane size from trajectory extent
    let maxX = 1000, maxY = 1000;
    results.trajectories.forEach(traj => {
        const xs = traj.trajectory.x;
        const ys = traj.trajectory.y;
        maxX = Math.max(maxX, Math.abs(Math.max(...xs)), Math.abs(Math.min(...xs)));
        maxY = Math.max(maxY, Math.abs(Math.max(...ys)), Math.abs(Math.min(...ys)));
    });
    const groundSize = Math.max(maxX, maxY) * 1.2;

    // Ground plane (green)
    traces.push({
        x: [-groundSize, groundSize, groundSize, -groundSize],
        y: [-groundSize, -groundSize, groundSize, groundSize],
        z: [0, 0, 0, 0],
        type: 'mesh3d',
        opacity: 0.2,
        color: 'green',
        name: 'Ground',
        showlegend: false
    });

    return (
        <div className="plot-container plot-3d">
            <Plot
                data={traces}
                layout={{
                    autosize: true,
                    title: { text: 'Fragment Trajectories', font: { size: 16, color: 'white' } },
                    scene: {
                        xaxis: { title: { text: 'x [m]', font: { size: 12, color: '#ccc' } }, gridcolor: '#333', color: 'white' },
                        yaxis: { title: { text: 'y [m]', font: { size: 12, color: '#ccc' } }, gridcolor: '#333', color: 'white' },
                        zaxis: { title: { text: 'z [m]', font: { size: 12, color: '#ccc' } }, gridcolor: '#333', color: 'white' },
                        bgcolor: '#1a1a1a',
                        camera: { eye: { x: 1.5, y: 1.5, z: 0.8 } }
                    },
                    paper_bgcolor: '#1a1a1a',
                    plot_bgcolor: '#1a1a1a',
                    font: { color: 'white' },
                    showlegend: true,
                    legend: { x: 0.02, y: 0.98, bgcolor: 'rgba(0,0,0,0.5)' },
                    margin: { l: 0, r: 0, t: 40, b: 0 }
                }}
                useResizeHandler={true}
                style={{ width: '100%', height: '100%' }}
                config={{ responsive: true }}
            />
        </div>
    );
}


// =============================================================================
// Statistics Plots
// =============================================================================

function StatisticsPlots({ results }) {
    const validStats = results.altitude_statistics.filter(s => s.n_passed > 0);

    // Get impact positions from impacts array (accurate ground positions)
    const impactPositions = [];
    if (results.impacts) {
        results.impacts.forEach(imp => {
            impactPositions.push({
                x: imp.position[0],
                y: imp.position[1]
            });
        });
    }

    // Use centroid from hit_probabilities (computed from same data)
    const hitProb = results.hit_probabilities || {};
    const centroidX = hitProb.target_centroid ? hitProb.target_centroid[0] : 0;
    const centroidY = hitProb.target_centroid ? hitProb.target_centroid[1] : 0;
    const maxDist = hitProb.max_distance || 100;

    // Create range circles
    const circleRadii = [100, 200, 500];
    const circleTraces = circleRadii.filter(r => r < maxDist * 2).map(r => {
        const theta = Array.from({ length: 50 }, (_, i) => (2 * Math.PI * i) / 49);
        return {
            x: theta.map(t => centroidX + r * Math.cos(t)),
            y: theta.map(t => centroidY + r * Math.sin(t)),
            type: 'scatter',
            mode: 'lines',
            line: { color: 'rgba(255,255,255,0.3)', dash: 'dot', width: 1 },
            name: `${r}m radius`,
            showlegend: true
        };
    });

    const altitudes = validStats.map(s => s.altitude);
    const rmsRadii = validStats.map(s => s.rms_radius || 0);

    return (
        <div className="stats-grid">
            {/* Impact Scatter Plot */}
            <div className="plot-container">
                <Plot
                    data={[
                        // Impact points
                        {
                            x: impactPositions.map(p => p.x),
                            y: impactPositions.map(p => p.y),
                            type: 'scatter',
                            mode: 'markers',
                            marker: { color: 'cyan', size: 6, opacity: 0.7 },
                            name: `Impacts (${impactPositions.length})`
                        },
                        // Centroid
                        {
                            x: [centroidX],
                            y: [centroidY],
                            type: 'scatter',
                            mode: 'markers',
                            marker: { color: 'red', size: 12, symbol: 'x' },
                            name: `Centroid (${centroidX.toFixed(0)}, ${centroidY.toFixed(0)})`
                        },
                        // Range circles
                        ...circleTraces
                    ]}
                    layout={{
                        autosize: true,
                        title: { text: 'Impact Positions (Ground Level)', font: { size: 14, color: 'white' } },
                        xaxis: {
                            title: { text: 'x [m]', font: { size: 12, color: '#ccc' } },
                            gridcolor: '#333',
                            color: 'white',
                            scaleanchor: 'y',
                            scaleratio: 1
                        },
                        yaxis: { title: { text: 'y [m]', font: { size: 12, color: '#ccc' } }, gridcolor: '#333', color: 'white' },
                        paper_bgcolor: '#1a1a1a',
                        plot_bgcolor: '#1a1a1a',
                        font: { color: 'white' },
                        margin: { l: 50, r: 20, t: 40, b: 50 },
                        showlegend: true,
                        legend: { x: 0.02, y: 0.98, bgcolor: 'rgba(0,0,0,0.5)' }
                    }}
                    useResizeHandler={true}
                    style={{ width: '100%', height: '100%' }}
                    config={{ responsive: true }}
                />
            </div>

            {/* RMS Radius vs Altitude */}
            <div className="plot-container">
                <Plot
                    data={[{
                        x: altitudes,
                        y: rmsRadii,
                        type: 'scatter',
                        mode: 'lines+markers',
                        line: { color: 'magenta', width: 2 },
                        marker: { size: 8, color: 'magenta' }
                    }]}
                    layout={{
                        autosize: true,
                        title: { text: 'Cloud RMS Radius vs Altitude', font: { size: 14, color: 'white' } },
                        xaxis: { title: { text: 'z [m]', font: { size: 12, color: '#ccc' } }, gridcolor: '#333', color: 'white' },
                        yaxis: { title: { text: 'rms radius [m]', font: { size: 12, color: '#ccc' } }, gridcolor: '#333', color: 'white' },
                        paper_bgcolor: '#1a1a1a',
                        plot_bgcolor: '#1a1a1a',
                        font: { color: 'white' },
                        margin: { l: 50, r: 20, t: 40, b: 50 }
                    }}
                    useResizeHandler={true}
                    style={{ width: '100%', height: '100%' }}
                    config={{ responsive: true }}
                />
            </div>

            {/* Stats Table */}
            <div className="plot-container">
                <div className="stats-table-container">
                    <h3>Altitude Statistics</h3>
                    <table className="stats-table">
                        <thead>
                            <tr>
                                <th>Altitude (m)</th>
                                <th>N Passed</th>
                                <th>RMS Radius (m)</th>
                                <th>Centroid X (m)</th>
                                <th>Centroid Y (m)</th>
                            </tr>
                        </thead>
                        <tbody>
                            {validStats.map((s, i) => (
                                <tr key={i}>
                                    <td>{s.altitude.toFixed(0)}</td>
                                    <td>{s.n_passed}</td>
                                    <td>{s.rms_radius ? s.rms_radius.toFixed(1) : '-'}</td>
                                    <td>{s.centroid ? s.centroid[0].toFixed(0) : '-'}</td>
                                    <td>{s.centroid ? s.centroid[1].toFixed(0) : '-'}</td>
                                </tr>
                            ))}
                        </tbody>
                    </table>

                    {/* Impact stats */}
                    <h3 style={{ marginTop: '20px' }}>Impact Statistics</h3>
                    <div className="impact-stats">
                        <p><strong>Total impacts:</strong> {hitProb.n_impacted || 0}</p>
                        <p><strong>Centroid:</strong> ({centroidX.toFixed(1)}, {centroidY.toFixed(1)}) m</p>
                        <p><strong>Max distance from centroid:</strong> {(hitProb.max_distance || 0).toFixed(1)} m</p>
                        <p><strong>Mean distance:</strong> {(hitProb.mean_distance || 0).toFixed(1)} m</p>
                    </div>
                </div>
            </div>
        </div>
    );
}


// =============================================================================
// Hit Probability Plot
// =============================================================================

function HitProbabilityPlot({ results }) {
    const { hit_probabilities } = results;

    if (!hit_probabilities) {
        return <div className="no-data">No hit probability data available</div>;
    }

    const { radii, probabilities, target_centroid, n_impacted } = hit_probabilities;

    return (
        <div className="hit-prob-container">
            <div className="hit-prob-info">
                <p>
                    <strong>Target centered on impact centroid:</strong> ({target_centroid ? target_centroid[0].toFixed(0) : 0}, {target_centroid ? target_centroid[1].toFixed(0) : 0}) m
                </p>
                <p>
                    <strong>Fragments impacted:</strong> {n_impacted || 0}
                </p>
            </div>
            <div className="plot-container plot-wide">
                <Plot
                    data={[{
                        x: radii,
                        y: probabilities.map(p => p * 100),
                        type: 'scatter',
                        mode: 'lines+markers',
                        line: { color: 'cyan', width: 2 },
                        marker: { size: 8, color: 'cyan' },
                        fill: 'tozeroy',
                        fillcolor: 'rgba(0, 255, 255, 0.1)'
                    }]}
                    layout={{
                        autosize: true,
                        title: { text: 'Hit Probability vs Lethal Radius', font: { size: 16, color: 'white' } },
                        xaxis: { title: { text: 'lethal radius [m]', font: { size: 12, color: '#ccc' } }, gridcolor: '#333', color: 'white' },
                        yaxis: { title: { text: 'P(hit) [%]', font: { size: 12, color: '#ccc' } }, range: [0, 105], gridcolor: '#333', color: 'white' },
                        paper_bgcolor: '#1a1a1a',
                        plot_bgcolor: '#1a1a1a',
                        font: { color: 'white' },
                        margin: { l: 60, r: 30, t: 50, b: 60 },
                        shapes: [{
                            type: 'line',
                            x0: radii[0], x1: radii[radii.length - 1],
                            y0: 50, y1: 50,
                            line: { color: 'red', width: 1, dash: 'dash' }
                        }],
                        annotations: [{
                            x: radii[radii.length - 1] * 0.9,
                            y: 55,
                            text: '50% threshold',
                            showarrow: false,
                            font: { color: 'red', size: 12 }
                        }]
                    }}
                    useResizeHandler={true}
                    style={{ width: '100%', height: '100%' }}
                    config={{ responsive: true }}
                />
            </div>
        </div>
    );
}


export default App;