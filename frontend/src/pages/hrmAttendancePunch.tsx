import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import api from '../api/client'

type Today = {
  employee_name?: string
  work_date?: string
  punch_in?: string
  punch_out?: string
  open?: boolean
  can_punch_in?: boolean
  can_punch_out?: boolean
}

const clock = (ts?: string) => {
  if (!ts) return '—'
  const m = String(ts).match(/(\d{2}):(\d{2})/)
  if (!m) return ts
  let h = +m[1]
  const ap = h >= 12 ? 'PM' : 'AM'
  h = h % 12 || 12
  return `${h}:${m[2]} ${ap}`
}

/** Punch In / Punch Out for the logged-in employee. Replaces the old attendance machine. */
export function MyAttendancePunch() {
  const qc = useQueryClient()
  const { data, isLoading, isError } = useQuery({
    queryKey: ['hrm-my-attendance'],
    queryFn: () => api.get('/hrm/attendance/me').then(r => r.data as Today),
    retry: false,
  })

  const punch = useMutation({
    mutationFn: (punch_type: 'in' | 'out') => api.post('/hrm/attendance/punch', { punch_type }),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['hrm-my-attendance'] })
      qc.invalidateQueries({ queryKey: ['hrm-att-monitor'] })
    },
    onError: (e: any) => alert(e?.response?.data?.detail || 'Could not record attendance'),
  })

  if (isError) return null
  const today = data || {}
  const inAt = today.punch_in || ''
  const outAt = today.punch_out || ''

  return (
    <div className="bg-white border rounded-xl p-4 flex flex-wrap items-center justify-between gap-3">
      <div>
        <h3 className="font-semibold text-[#002B5B]">Attendance</h3>
        <p className="text-xs text-gray-500 mt-0.5">
          {isLoading ? 'Loading today’s attendance…' : (
            <>
              In {clock(inAt)} · Out {clock(outAt)}
              {today.open ? ' · you are in' : inAt ? ' · day closed' : ' · not punched in'}
            </>
          )}
        </p>
      </div>
      <div className="flex gap-2">
        <button
          type="button"
          disabled={punch.isPending || !today.can_punch_in}
          onClick={() => punch.mutate('in')}
          className="px-4 py-2 rounded-lg bg-green-700 text-white text-sm font-medium disabled:opacity-40"
        >
          Punch In
        </button>
        <button
          type="button"
          disabled={punch.isPending || !today.can_punch_out}
          onClick={() => punch.mutate('out')}
          className="px-4 py-2 rounded-lg bg-[#002B5B] text-white text-sm font-medium disabled:opacity-40"
        >
          Punch Out
        </button>
      </div>
    </div>
  )
}
