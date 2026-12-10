export function riskColor(demandStatus) {
  if (demandStatus === 'HIGH_DEMAND') return '#dc2626'
  if (demandStatus === 'LOW_DEMAND') return '#f59e0b'
  if (demandStatus === 'NONE' || demandStatus === 'NORMAL') return '#16a34a'
  return '#64748b'
}
