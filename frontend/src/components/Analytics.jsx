import { useEffect, useState } from 'react'
import { API_BASE } from '../api.js'

export default function Analytics({ predictions, prediction, stationCount, onStationChange }) {
  const rows = Object.values(predictions).filter(Boolean)
  const counts = ['HIGH_DEMAND','NORMAL','LOW_DEMAND'].map(k => rows.filter(r => r.risk_status === k).length)
  const total = rows.reduce((s,r) => s+r.predicted_trip_count,0)
  const top = [...rows].sort((a,b) => b.predicted_trip_count-a.predicted_trip_count).slice(0,5)
  const station = prediction?.station_id
  const date = prediction?.forecast_hour?.slice(0,10)
  const key = `${station}/${date}`
  const [profile,setProfile] = useState(null)
  const [error,setError] = useState('')
  const [busy,setBusy] = useState(false)
  useEffect(() => { setProfile(null); setError(''); setBusy(false) }, [key])
  async function load() {
    setBusy(true); setError('')
    try {
      const response = await fetch(`${API_BASE}/api/daily-profile`, {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({station_id:station,target_time:date+'T00:00:00'})})
      const data = await response.json()
      if (!response.ok) throw new Error(data.detail || 'Profile unavailable')
      setProfile({...data,key})
    } catch(e) { setError(String(e.message)) } finally { setBusy(false) }
  }
  const points = profile?.key === key ? profile.points : []
  const max = Math.max(1,...points.flatMap(p=>[p.actual??0,p.predicted??0]))
  const x = h => 30+h*12.8, y = v => 125-v/max*105
  function segments(field) {
    return points.map((p,i) => i>0 && p[field]!=null && points[i-1][field]!=null ? <line key={i} x1={x(points[i-1].hour)} y1={y(points[i-1][field])} x2={x(p.hour)} y2={y(p[field])} stroke={field==='actual'?'#0284c7':'#ea580c'} strokeWidth="2"/> : null)
  }
  if (!rows.length) return null
  return <div className="space-y-4">
    <section className="rounded-xl border border-slate-200 p-4">
      <h3 className="font-semibold">Network overview</h3>
      <p className="text-xs text-slate-500">{rows[0].forecast_hour.replace('T',' ')} · {rows.length}/{stationCount} stations</p>
      {rows.length<stationCount && <p className="text-xs text-amber-700">Partial results — some forecasts unavailable.</p>}
      <p className="mt-2 text-xl font-semibold">{total.toFixed(1)} <span className="text-xs font-normal">predicted trips / hour</span></p>
      <div className="mt-2 grid grid-cols-3 gap-2 text-center text-sm">{['High','Normal','Low'].map((label,i)=><div key={label} className="rounded-lg bg-slate-50 p-2"><strong style={{color:['#dc2626','#059669','#d97706'][i]}}>{counts[i]}</strong><div>{label}</div></div>)}</div>
    </section>
    <section className="rounded-xl border border-slate-200 p-4"><h3 className="font-semibold">Top 5 stations by demand</h3><p className="text-xs text-slate-500">Ranked by expected rentals, not inventory shortage.</p>{top.map(r=><button type="button" key={r.station_id} onClick={()=>onStationChange(r.station_id)} className="flex w-full items-center justify-between gap-2 border-b border-slate-100 py-2 text-left text-sm hover:text-sky-700"><span>{r.station_name}</span><strong>{r.predicted_trip_count.toFixed(1)}</strong></button>)}</section>
    <section className="rounded-xl border border-slate-200 p-4"><h3 className="font-semibold">Daily demand profile</h3><p className="text-xs text-slate-500">{prediction?.station_name} · {date} · Jersey City time</p><button type="button" disabled={busy||!station} onClick={load} className="my-2 rounded-lg bg-sky-700 px-3 py-2 text-sm text-white disabled:opacity-50">{busy?'Loading…':'Show hourly profile'}</button>{error && <p className="text-xs text-red-700">{error}</p>}{points.length>0 && <><svg viewBox="0 0 340 150" className="w-full" role="img" aria-label="Hourly actual and predicted rentals">{[0,.5,1].map(v=><g key={v}><line x1="30" x2="325" y1={y(v*max)} y2={y(v*max)} stroke="#cbd5e1"/><text x="26" y={y(v*max)+3} fontSize="9" textAnchor="end">{(v*max).toFixed(1)}</text></g>)}{[0,6,12,18,23].map(h=><text key={h} x={x(h)} y="142" fontSize="9" textAnchor="middle">{h}:00</text>)}{segments('actual')}{segments('predicted')}{points.map(p=>p.predicted!=null&&<circle key={p.hour} cx={x(p.hour)} cy={y(p.predicted)} r="2" fill="#ea580c"><title>{p.hour}:00 predicted {p.predicted}, actual {p.actual??'unavailable'}</title></circle>)}</svg><p className="text-xs"><span className="text-sky-700">● Actual</span> · <span className="text-orange-600">● Predicted</span></p><p className="mt-2 text-xs text-slate-500">{points.filter(p=>p.lag_source==='observed').length} hours with observed lag; {points.filter(p=>p.lag_source&&p.lag_source!=='observed').length} with estimated lag. Independent hourly estimates, not a 24-hour-ahead forecast. Missing actual values are not zero.</p></>}</section>
  </div>
}
