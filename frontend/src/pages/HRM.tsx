import { useState, useEffect, useMemo, useRef, type ReactNode } from 'react'
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import api from '../api/client'
import { useTrackTab } from '../lib/usageTracker'
import { useAuth } from '../store/auth'
import { FREQUENCIES, PRIORITIES, WEEKDAYS, MONTHS, priorityStyle, SCHEDULE_RULE_FREQS, todayIst } from './hrmConstants'
import { loadHrmLang, saveHrmLang, t, type HrmLang } from './hrmI18n'
import { OrgChart } from './hrmOrgChart'
import {
  AttendanceReport, BreakConfirmModal, DwrReport, HolidayModal, HoldModal, OfficeTimeBar, ScheduleRuleInput, SlotList,
  WeekdayPairInput, weekdayPairValid, WorkingHoursReport, sendWithOverlapConfirm, type BreakInfo,
} from './hrmWorkTime'
import {
  AssignExtraFields, AssignViewToggle, AssignedByMeTable, AssignmentMandatoryActionGate, AssignmentReviewList,
  EMPTY_ASSIGN_EXTRA, WorkTrackerTab, assignExtraPayload, type AssignExtra, type AssignView,
} from './hrmAssignments'
import { AttendanceMonitorReport } from './hrmAttendanceMonitor'
import { MyAttendancePunch } from './hrmAttendancePunch'

type Tab = 'dashboard' | 'check' | 'approvals' | 'tracker' | 'employees' | 'responsibilities' | 'tasks' | 'hod' | 'issues' | 'appraisal' | 'performance' | 'reports' | 'hierarchy'

const FREQ_HEADING_ORDER = ['Daily', 'Twice a Week', 'Weekly', 'Fortnightly', 'Monthly', 'Quarterly', 'Yearly']

/** Employee Check lists: one heading per frequency (Daily, Weekly, Fortnightly, …). */
function withFrequencyHeadings(items: any[], renderItem: (i: any) => ReactNode, keyPrefix: string): ReactNode[] {
  const groups: Record<string, any[]> = {}
  items.forEach(i => { (groups[i.frequency || 'Other'] ||= []).push(i) })
  const rank = (f: string) => { const k = FREQ_HEADING_ORDER.indexOf(f); return k < 0 ? 99 : k }
  return Object.keys(groups).sort((a, b) => rank(a) - rank(b)).flatMap(f => [
    <li key={`${keyPrefix}-h-${f}`} className="px-4 py-1.5 bg-gray-50 text-[11px] font-semibold uppercase tracking-wide text-gray-500">
      {f} Responsibilities ({groups[f].length})
    </li>,
    ...groups[f].map(renderItem),
  ])
}

function achievedPctOrNull(raw: string | undefined): number | null {
  const text = String(raw ?? '').trim()
  if (!/^\d{1,3}$/.test(text)) {
    alert('Enter achieved % from 1 to 100')
    return null
  }
  const n = Number(text)
  if (n < 1 || n > 100) {
    alert('Enter achieved % from 1 to 100')
    return null
  }
  return n
}

const ONE_TIME_STATUSES = ['Pending', 'In Progress', 'Done', 'Approved', 'Rejected', 'On Hold'] as const
// Leave is set from the Employee Check header (Leave button), not per item.
const TASK_LOG_STATUSES = ['Done', 'Partial', 'Missed', 'Blocked', 'N/A'] as const
const TIMED_STATUSES = ['Done', 'Partial']
const OFFICE_FIRST_MSG = 'Please start Office Time before starting a Responsibility or Task.'
const CATEGORIES = ['General', 'Quality', 'Production', 'Accounts', 'Purchase', 'Sales', 'Store', 'HR', 'Other']
const ISSUE_TYPES = ['General', 'Discipline', 'Quality', 'Attendance', 'Behaviour', 'Task Failure', 'Dependency Missed', 'Policy Violation', 'Workplace Incident', 'Performance', 'Complaint']
const SEVERITIES = ['Minor', 'Moderate', 'Major']
const ISSUE_STATUSES = ['Open', 'Resolve', 'Hold', 'Cancel'] as const

/** Column header with inline filter control (reserved for dense tables) */
function _ColFilter({ label, children }: { label: string; children: ReactNode }) {
  return (
    <th className="text-left px-2 py-1.5 align-bottom">
      <div className="text-[10px] font-semibold text-gray-500 uppercase">{label}</div>
      <div className="mt-0.5">{children}</div>
    </th>
  )
}
void _ColFilter

const issueStatusStyle = (s: string) => {
  if (s === 'Resolve' || s === 'Resolved') return 'bg-green-100 text-green-800'
  if (s === 'Open') return 'bg-blue-100 text-blue-800'
  if (s === 'Hold') return 'bg-orange-100 text-orange-800'
  if (s === 'Cancel') return 'bg-red-100 text-red-800'
  return 'bg-gray-100 text-gray-600'
}

const today = () => todayIst()
const fmt7Days = () => { const d = new Date(); d.setDate(d.getDate() - 6); return d.toISOString().split('T')[0] }
const fmtMonth = () => { const d = new Date(); return `${d.getFullYear()}-${String(d.getMonth()+1).padStart(2,'0')}-01` }

const statusLabel = (s: string) => {
  if (s === 'Done') return '✅'
  if (s === 'Partial') return '⚠️'
  if (s === 'Missed') return '❌'
  if (s === 'Blocked') return '🔴'
  if (s === 'Leave') return '🏖'
  if (s === 'N/A') return '—'
  return '○'
}

const statusBg = (s: string) => {
  if (s === 'Done') return 'bg-green-500 text-white'
  if (s === 'Partial') return 'bg-yellow-400 text-white'
  if (s === 'Missed') return 'bg-red-500 text-white'
  if (s === 'Blocked') return 'bg-purple-600 text-white'
  if (s === 'Leave') return 'bg-slate-500 text-white'
  if (s === 'N/A') return 'bg-gray-500 text-white'
  return 'bg-gray-200 text-gray-500'
}

const oneTimeStatusStyle = (s: string) => {
  if (s === 'Pending') return 'bg-gray-100 text-gray-700'
  if (s === 'In Progress') return 'bg-blue-100 text-blue-700'
  if (s === 'Done') return 'bg-amber-100 text-amber-800'
  if (s === 'Approved') return 'bg-green-100 text-green-700'
  if (s === 'Rejected') return 'bg-red-100 text-red-700'
  return 'bg-gray-100 text-gray-600'
}

const fmtDuration = (mins: number) => {
  if (!mins || mins <= 0) return '—'
  if (mins < 60) return `${mins}m`
  const h = Math.floor(mins / 60)
  const m = mins % 60
  return m ? `${h}h ${m}m` : `${h}h`
}

const fmtDate = (iso: string) => {
  if (!iso) return '—'
  const d = new Date(iso.replace(' ', 'T'))
  if (Number.isNaN(d.getTime())) return iso.split(' ')[0] || iso
  return d.toLocaleDateString('en-IN', { day: '2-digit', month: 'short', year: 'numeric' })
}

const fmtDateTime = (iso: string) => {
  if (!iso) return '—'
  const d = new Date(iso.replace(' ', 'T'))
  if (Number.isNaN(d.getTime())) return iso
  return d.toLocaleString('en-IN', { day: '2-digit', month: 'short', hour: '2-digit', minute: '2-digit' })
}

function toDatetimeLocal(s?: string) {
  if (!s) return ''
  return String(s).replace(' ', 'T').slice(0, 16)
}

function timerBadgeClass(st: string) {
  if (st === 'Completed') return 'bg-green-100 text-green-800'
  if (st === 'Active' || st === 'In Progress') return 'bg-blue-100 text-blue-800'
  if (st === 'Paused') return 'bg-amber-100 text-amber-900'
  return 'bg-gray-100 text-gray-600'
}

function LinkedPersonLine({ item }: { item: any }) {
  const name = item?.linked_to_employee_name
  return (
    <p className="text-xs text-indigo-800 mt-0.5">
      Supervisor / Approver: {name ? <b>{name}</b> : <span className="text-gray-500">Self-complete</span>}
    </p>
  )
}

function BackupPersonLine({ item }: { item: any }) {
  const name = item?.backup_employee_name
  if (!name) return null
  return (
    <p className="text-xs text-violet-800 mt-0.5">
      Backup: <b>{name}</b>
    </p>
  )
}

export default function HRM() {
  const qc = useQueryClient()
  const authUser = useAuth(s => s.user)
  const { data: scopeApi } = useQuery({
    queryKey: ['hrm-scope'],
    queryFn: () => api.get('/hrm/scope').then(r => r.data),
  })
  const scope = scopeApi || authUser?.hrm_scope
  const userRole = scope?.role || authUser?.role || ''
  const canManageOrg = scope?.can_manage_org ?? (userRole === 'Super Admin' || userRole === 'Admin' || userRole === 'Sir')
  const canViewEmployeeList = scope?.can_view_employee_list ?? (userRole === 'Super Admin' || userRole === 'Admin')
  const scopeLevel = scope?.level || 'all'
  const isEmployeeScope = scopeLevel === 'self'
  const isHodSelfCheck = userRole === 'HOD' || !!scope?.is_hod
  const canAssignTasks = !isEmployeeScope
  const canSelfAssignTask = false
  const canAssignWork = scope?.can_assign_work ?? !isEmployeeScope
  const canCreateTask = canAssignWork || canSelfAssignTask
  const canEditAssignments = scope?.can_edit_assignments ?? (canManageOrg || userRole === 'HOD')
  const canMutateRecords = canManageOrg || userRole === 'HOD' || !!scope?.is_hod || (scope?.can_mutate_assignment_records ?? false)
  const canDeleteHrm = scope?.can_delete_hrm_records ?? canManageOrg
  const canEditTaskRecords = scope?.can_mutate_assignment_records ?? canManageOrg
  const canUseEmployeeCheck = scope?.can_use_employee_check ?? (userRole === 'HOD' || userRole === 'Employee' || !canViewEmployeeList)
  const canViewDashboard = scope?.can_view_dashboard ?? (canManageOrg || userRole === 'HOD')

  const [lang, setLang] = useState<HrmLang>(() => loadHrmLang())
  const setLangPersist = (l: HrmLang) => { setLang(l); saveHrmLang(l) }

  const [tab, setTab] = useState<Tab>('dashboard')
  useTrackTab(tab)
  const [selDept, setSelDept] = useState<number | ''>('')
  const [selEmp, setSelEmp] = useState<number | ''>('')
  const [hodDept, setHodDept] = useState<number | ''>('')
  const [hodEmp, setHodEmp] = useState<number | ''>('')
  const [appraisalEmp, setAppraisalEmp] = useState<number | ''>('')
  const [fromDate, setFromDate] = useState(fmt7Days())
  const [toDate, setToDate] = useState(today())
  const [appraisalFrom, setAppraisalFrom] = useState(fmtMonth())
  const [appraisalTo, setAppraisalTo] = useState(today())
  const [checkDate, setCheckDate] = useState(today())
  const [checkEmp, setCheckEmp] = useState<number | ''>('')
  const [showDailyGuide, setShowDailyGuide] = useState(false)

  const [showDeptForm, setShowDeptForm] = useState(false)
  const [showEmpForm, setShowEmpForm] = useState(false)
  const [showRespForm, setShowRespForm] = useState(false)
  const [showTaskForm, setShowTaskForm] = useState(false)
  const [showIssueForm, setShowIssueForm] = useState(false)
  const [taskStatusFilter, setTaskStatusFilter] = useState('')
  const [taskPriorityFilter, setTaskPriorityFilter] = useState('')
  const [taskTitleFilter, setTaskTitleFilter] = useState('')
  const [taskAssignedByFilter, setTaskAssignedByFilter] = useState('')
  const [respTitleFilter, setRespTitleFilter] = useState('')
  const [respFreqFilter, setRespFreqFilter] = useState('')
  const [respPriorityFilter, setRespPriorityFilter] = useState('')
  const [respAssignedByFilter, setRespAssignedByFilter] = useState('')
  const [manualTimeOpen, setManualTimeOpen] = useState<number | null>(null)
  const [manualTimeVal, setManualTimeVal] = useState('')
  const [dwrManualId, setDwrManualId] = useState<number | null>(null)
  const [dwrManualStart, setDwrManualStart] = useState('')
  const [dwrManualEnd, setDwrManualEnd] = useState('')
  const [empNameSuggest, setEmpNameSuggest] = useState<any[]>([])
  const [audioPreview, setAudioPreview] = useState<string | null>(null)
  void audioPreview
  const issueAudioRecRef = useRef<MediaRecorder | null>(null)
  const issueAudioChunks = useRef<Blob[]>([])

  const [completeModal, setCompleteModal] = useState<{ id: number; title: string } | null>(null)
  const [completeNotes, setCompleteNotes] = useState('')
  const [approvalModal, setApprovalModal] = useState<{ id: number; title: string; action: 'approve' | 'reject' } | null>(null)
  const [approvalNotes, setApprovalNotes] = useState('')
  const [approvalPct, setApprovalPct] = useState('')
  const [inboxPct, setInboxPct] = useState<Record<string, string>>({})
  const [extendDue, setExtendDue] = useState<Record<number, string>>({})
  const [approvalEmpFilter, setApprovalEmpFilter] = useState('')
  const [approvalTypeFilter, setApprovalTypeFilter] = useState('')
  const [approvalStatusFilter, setApprovalStatusFilter] = useState('')
  const [approvalDateFrom, setApprovalDateFrom] = useState('')
  const [approvalDateTo, setApprovalDateTo] = useState('')
  const [approvalDetailKey, setApprovalDetailKey] = useState<string | null>(null)
  const [hodSubTab, setHodSubTab] = useState<'responsibilities' | 'tasks'>('responsibilities')
  const [reportsSubTab, setReportsSubTab] = useState<'monitor' | 'attendance' | 'dwr' | 'hours' | 'performance' | 'tasks' | 'faults' | 'appraisal'>('monitor')
  const [reportsDept, setReportsDept] = useState<any>('')
  const [reportsEmp, setReportsEmp] = useState<any>('')
  const [checkTitleFilter, setCheckTitleFilter] = useState('')
  const [breakPrompt, setBreakPrompt] = useState<
    | { kind: 'resp'; id: number; log_date: string; title: string; breaks: BreakInfo[] }
    | { kind: 'task'; id: number; notes: string; title: string; breaks: BreakInfo[]; outcome?: string; blocker_employee_id?: number }
    | null
  >(null)
  const [holdTask, setHoldTask] = useState<{ id: number; title: string } | null>(null)
  const [showHolidays, setShowHolidays] = useState(false)
  const [editDept, setEditDept] = useState<any>(null)
  const [editEmp, setEditEmp] = useState<any>(null)
  const [editResp, setEditResp] = useState<any>(null)
  const [editTask, setEditTask] = useState<any>(null)

  // Blocked modal
  const [blockedModal, setBlockedModal] = useState<{ respId: number; date: string } | null>(null)
  const [blockedForm, setBlockedForm] = useState({ blocker_employee_id: '' as any, blocker_reason: '', marked_by: '' })

  const [deptForm, setDeptForm] = useState({ name: '', description: '', hod_name: '' })
  const [empForm, setEmpForm] = useState({ name: '', emp_code: '', biometric_code: '', department_id: '' as any, designation: '', phone: '', email: '', join_date: '', reports_to_employee_id: '' as any })
  const [respForm, setRespForm] = useState({
    employee_id: '' as any, title: '', description: '', frequency: 'Daily', category: 'General',
    added_by: '', assigned_by_employee_id: '' as any, priority: 'Medium', mandatory: false, schedule_weekday: '', schedule_month_day: 0,
    schedule_month: 0, schedule_rule: '', expected_time: '', kpi_weightage: '' as any, linked_to_employee_id: '' as any,
    backup_employee_id: '' as any, backup_allocation_value: 1, backup_allocation_unit: 'days',
  })
  const [taskForm, setTaskForm] = useState({
    employee_id: '' as any, title: '', description: '', due_date: '', assigned_by: '', assigned_by_employee_id: '' as any, priority: 'Medium',
    linked_to_employee_id: '' as any,
  })
  const [reassignForm, setReassignForm] = useState({
    original_responsibility_id: '' as any, to_employee_id: '' as any, reassignment_date: today(),
    date_from: today(), date_to: today(),
  })
  const [reassignTaskModal, setReassignTaskModal] = useState<any>(null)
  const [issueForm, setIssueForm] = useState({
    subject_user_id: '' as any,
    employee_id: '' as any,
    issue_type: 'General',
    severity: 'Minor',
    title: '',
    description: '',
    caused_by_user_id: '' as any,
    caused_by_employee_id: '' as any,
    status: 'Open',
    audio_url: '',
  })
  const [issueEmpSearch, setIssueEmpSearch] = useState('')
  const [issueCauseSearch, setIssueCauseSearch] = useState('')
  const [issueStatusFilter, setIssueStatusFilter] = useState('')
  const [issueQ, setIssueQ] = useState('')
  const [editIssue, setEditIssue] = useState<any | null>(null)
  const [issueHistory, setIssueHistory] = useState<any[]>([])
  const [showHistoryId, setShowHistoryId] = useState<number | null>(null)
  const [issueVoiceTarget, setIssueVoiceTarget] = useState<'title' | 'description'>('description')
  const [issueListening, setIssueListening] = useState(false)
  const [issueVoiceStatus, setIssueVoiceStatus] = useState('')
  const issueRecRef = useRef<any>(null)
  const [issueComment, setIssueComment] = useState('')
  const [issueAttachmentName, setIssueAttachmentName] = useState('')

  // Quick assign (dashboard) — separate responsibility vs task flows without Item Type label
  const [quickResp, setQuickResp] = useState({
    mode: 'responsibility' as 'responsibility' | 'task',
    employee_id: '' as any, department_id: '' as any, title: '', description: '',
    frequency: 'Daily', category: 'General', added_by: '', assigned_by_employee_id: '' as any, due_date: '',
    priority: 'Medium', mandatory: false, schedule_weekday: '', schedule_month_day: 0,
    schedule_month: 0, schedule_rule: '', expected_time: '', kpi_weightage: '' as any, linked_to_employee_id: '' as any,
    backup_employee_id: '' as any, backup_allocation_value: 1, backup_allocation_unit: 'days',
  })
  const [assignExtra, setAssignExtra] = useState<AssignExtra>(EMPTY_ASSIGN_EXTRA)
  const [assignView, setAssignView] = useState<AssignView>('to_me')
  const [showQuickResp, setShowQuickResp] = useState(false)
  const [voiceText, setVoiceText] = useState('')
  const [isListening, setIsListening] = useState(false)
  const [aiParsing, setAiParsing] = useState(false)
  const [aiParsed, setAiParsed] = useState<any>(null)
  const [speakOpen, setSpeakOpen] = useState(false)
  const [speakKind, setSpeakKind] = useState<'' | 'task' | 'responsibility' | 'fault'>('')
  const [speakFault, setSpeakFault] = useState({ employee_id: '' as any, title: '', issue_type: 'General', severity: 'Minor' })
  const [faultReply, setFaultReply] = useState('')
  const [completeOutcome, setCompleteOutcome] = useState('Done')
  const [completeBlocker, setCompleteBlocker] = useState('')

  const respImportRef = useRef<HTMLInputElement>(null)
  const taskImportRef = useRef<HTMLInputElement>(null)

  const parseLocally = (text: string) => {
    setAiParsing(true)
    const lowerText = text.toLowerCase()
    let matchedEmp: any = null
    let bestScore = 0
    ;(allEmps as any[]).forEach((e: any) => {
      const nameParts = e.name.toLowerCase().split(' ')
      let score = 0
      nameParts.forEach((part: string) => { if (part.length > 2 && lowerText.includes(part)) score++ })
      if (score > bestScore) { bestScore = score; matchedEmp = e }
    })
    let frequency = 'Daily'
    if (lowerText.includes('weekly')) frequency = 'Weekly'
    else if (lowerText.includes('fortnight')) frequency = 'Fortnightly'
    else if (lowerText.includes('monthly')) frequency = 'Monthly'
    else if (lowerText.includes('quarter')) frequency = 'Quarterly'
    else if (lowerText.includes('yearly') || lowerText.includes('annual')) frequency = 'Yearly'
    const taskHints = ['by friday', 'by monday', 'by tuesday', 'by wednesday', 'by thursday', 'by saturday', 'by sunday', 'one time', 'one-time', 'audit', 'complete the', 'finish the', 'before ']
    let mode: 'responsibility' | 'task' = taskHints.some(h => lowerText.includes(h)) ? 'task' : 'responsibility'
    let dueDate = ''
    if (mode === 'task') {
      const dayMatch = lowerText.match(/by\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)/i)
      if (dayMatch) {
        const days = ['sunday', 'monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday']
        const target = days.indexOf(dayMatch[1].toLowerCase())
        const d = new Date()
        const diff = (target - d.getDay() + 7) % 7 || 7
        d.setDate(d.getDate() + diff)
        dueDate = d.toISOString().split('T')[0]
      }
    }
    let title = text
    if (matchedEmp) {
      matchedEmp.name.split(' ').forEach((part: string) => {
        title = title.replace(new RegExp(part, 'gi'), '').trim()
      })
    }
    title = title.replace(/\b(from now on|daily|weekly|monthly|fortnightly|quarterly|yearly|will|shall|must|the|and|or)\b/gi, '').replace(/\s+/g, ' ').trim()
    if (!title) title = text
    const parsed = { mode, employee_id: matchedEmp?.id || null, employee_name: matchedEmp?.name || '', department_id: matchedEmp?.department_id || null, title, frequency, category: 'General', due_date: dueDate }
    setAiParsed(parsed)
    setQuickResp(f => ({
      ...f,
      mode,
      employee_id: parsed.employee_id || '',
      department_id: parsed.department_id || '',
      title: parsed.title,
      description: '',
      frequency: parsed.frequency,
      category: 'General',
      due_date: dueDate,
    }))
    setShowQuickResp(true)
    setAiParsing(false)
  }

  const playBeep = () => {
    try {
      const Ctx = (window as any).AudioContext || (window as any).webkitAudioContext
      if (!Ctx) return
      const ctx = new Ctx()
      const osc = ctx.createOscillator()
      const gain = ctx.createGain()
      osc.frequency.value = 880
      gain.gain.value = 0.05
      osc.connect(gain)
      gain.connect(ctx.destination)
      osc.start()
      osc.stop(ctx.currentTime + 0.12)
    } catch { /* beep is optional */ }
  }

  const startListening = () => {
    const SR = (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition
    if (!SR) { alert('Speech recognition requires Chrome or Edge.'); return }
    const recognition = new SR()
    recognition.lang = lang === 'hi' ? 'hi-IN' : 'en-IN'
    recognition.continuous = false
    recognition.interimResults = false
    recognition.onstart = () => setIsListening(true)
    recognition.onend = () => setIsListening(false)
    recognition.onresult = (e: any) => {
      const text = e.results[0][0].transcript
      setVoiceText(text)
      if (speakKind === 'fault') setSpeakFault(f => ({ ...f, title: text }))
      else parseLocally(text)
    }
    recognition.onerror = () => setIsListening(false)
    recognition.start()
  }

  useEffect(() => {
    if (!scope) return
    if (scope.level === 'self' && scope.employee_id) {
      setSelEmp(scope.employee_id)
      setAppraisalEmp(scope.employee_id)
      setCheckEmp(scope.employee_id)
      if (scope.department_id) setSelDept(scope.department_id)
    }
    if (scope.level === 'department' && scope.department_id) {
      setSelDept(scope.department_id)
      setHodDept(scope.department_id)
    }
  }, [scope?.level, scope?.employee_id, scope?.department_id])

  // ── Queries ──────────────────────────────────────────────────────────────────
  const { data: depts = [] } = useQuery({ queryKey: ['hrm-depts'], queryFn: () => api.get('/hrm/departments').then(r => r.data) })
  const { data: employees = [] } = useQuery({ queryKey: ['hrm-emps', selDept], queryFn: () => api.get(`/hrm/employees${selDept ? `?department_id=${selDept}` : ''}`).then(r => r.data) })
  const { data: allEmps = [] } = useQuery({ queryKey: ['hrm-all-emps'], queryFn: () => api.get('/hrm/employees').then(r => r.data) })
  const { data: pickersEmps = [] } = useQuery({
    queryKey: ['hrm-pickers-emps'],
    queryFn: () => api.get('/hrm/employees/for-pickers').then(r => r.data),
  })
  const { data: blockerChoices = [] } = useQuery({
    queryKey: ['hrm-blocker-choices'],
    queryFn: () => api.get('/hrm/employees/blocker-choices').then(r => r.data),
  })
  const { data: pendingApprovals, refetch: refetchPendingApprovals } = useQuery({
    queryKey: ['hrm-pending-approvals', scope?.employee_id],
    queryFn: () => api.get('/hrm/approvals/pending').then(r => r.data),
    enabled: !!scope?.employee_id,
    refetchInterval: 60_000,
  })
  const { data: assignSummary } = useQuery({
    queryKey: ['hrm-assign', 'summary', scope?.employee_id],
    queryFn: () => api.get('/hrm/assignments/summary').then(r => r.data),
    enabled: !!scope?.employee_id,
    refetchInterval: 60_000,
  })
  const trackerBadge = assignSummary
    ? (assignSummary.assigned_to_me?.needs_my_action || 0) + (assignSummary.assigned_by_me?.needs_my_action || 0)
      + (assignSummary.hod_inbox?.needs_my_action || 0)
    : 0
  const { data: responsibilities = [] } = useQuery({
    queryKey: ['hrm-resps', selDept, selEmp],
    queryFn: () => api.get(`/hrm/responsibilities${selDept ? `?department_id=${selDept}` : ''}${selEmp ? `${selDept ? '&' : '?'}employee_id=${selEmp}` : ''}`).then(r => r.data)
  })
  const { data: hodData } = useQuery({
    queryKey: ['hrm-hod', hodDept, hodEmp, fromDate, toDate],
    queryFn: () => api.get(`/hrm/hod-dashboard/${hodDept}?from_date=${fromDate}&to_date=${toDate}${hodEmp ? `&employee_id=${hodEmp}` : ''}`).then(r => r.data),
    enabled: !!hodDept,
  })
  const reportEmpId = reportsEmp || (scopeLevel === 'self' ? scope?.employee_id : '')
  const reportDeptId = reportsDept || (scopeLevel === 'department' ? scope?.department_id : '')
  const { data: issues = [] } = useQuery({
    queryKey: ['hrm-issues', selDept, selEmp, fromDate, toDate, issueStatusFilter, issueQ],
    queryFn: () => {
      const p = new URLSearchParams()
      if (selDept) p.set('department_id', String(selDept))
      if (selEmp) p.set('employee_id', String(selEmp))
      if (fromDate) p.set('from_date', fromDate)
      if (toDate) p.set('to_date', toDate)
      if (issueStatusFilter) p.set('status', issueStatusFilter)
      if (issueQ.trim()) p.set('q', issueQ.trim())
      return api.get(`/hrm/issues?${p.toString()}`).then(r => r.data)
    },
    enabled: tab === 'issues' || (tab === 'reports' && reportsSubTab === 'faults'),
  })
  const { data: issueUsers = [] } = useQuery({
    queryKey: ['hrm-issue-users', issueEmpSearch || issueCauseSearch],
    queryFn: () => api.get('/hrm/issues/users', {
      params: { q: issueEmpSearch || issueCauseSearch || '', limit: 80 },
    }).then(r => r.data),
    enabled: tab === 'issues' && (showIssueForm || !!editIssue),
  })
  const { data: issueUsersForFilter = [] } = useQuery({
    queryKey: ['hrm-issue-users-all'],
    queryFn: () => api.get('/hrm/issues/users', { params: { limit: 200 } }).then(r => r.data),
    enabled: tab === 'issues',
  })
  const appraisalTarget = (tab === 'reports' && reportsSubTab === 'appraisal')
    ? (reportsEmp || (scopeLevel === 'self' ? scope?.employee_id : ''))
    : appraisalEmp
  const { data: appraisalData } = useQuery({
    queryKey: ['hrm-appraisal', appraisalTarget, fromDate, toDate, appraisalFrom, appraisalTo],
    queryFn: () => {
      const from = tab === 'reports' ? fromDate : appraisalFrom
      const to = tab === 'reports' ? toDate : appraisalTo
      return api.get(`/hrm/appraisal/${appraisalTarget}?from_date=${from}&to_date=${to}`).then(r => r.data)
    },
    enabled: !!appraisalTarget && (tab === 'appraisal' || (tab === 'reports' && reportsSubTab === 'appraisal')),
  })
  const { data: myPendingFaults = [] } = useQuery({
    queryKey: ['hrm-my-faults', scope?.employee_id],
    queryFn: () => api.get(`/hrm/issues?employee_id=${scope?.employee_id}&status=Pending`).then(r => r.data),
    enabled: !!scope?.employee_id,
  })
  const { data: dayCheck, isFetching: dayCheckLoading } = useQuery({
    queryKey: ['hrm-employee-check', checkEmp, checkDate],
    queryFn: () => api.get(`/hrm/employee-check/${checkEmp}?check_date=${checkDate}`).then(r => r.data),
    enabled: !!checkEmp && (tab === 'check' || tab === 'hod' || (tab === 'dashboard' && isEmployeeScope)),
    refetchInterval: tab === 'check' ? 60_000 : false,
  })
  const { data: perfData = [] } = useQuery({
    queryKey: ['hrm-perf', reportDeptId, reportEmpId, fromDate, toDate],
    queryFn: () => api.get(`/hrm/performance?from_date=${fromDate}&to_date=${toDate}${reportDeptId ? `&department_id=${reportDeptId}` : ''}${reportEmpId ? `&employee_id=${reportEmpId}` : ''}`).then(r => r.data),
    enabled: tab === 'reports' && reportsSubTab === 'performance',
  })
  const myTaskEmpId = isEmployeeScope ? scope?.employee_id : null
  const { data: myTasks = [] } = useQuery({
    queryKey: ['hrm-my-tasks', myTaskEmpId],
    queryFn: () => api.get(`/hrm/one-time-tasks?employee_id=${myTaskEmpId}`).then(r => r.data),
    enabled: tab === 'dashboard' && !!myTaskEmpId,
  })
  const { data: oneTimeTasks = [] } = useQuery({
    queryKey: ['hrm-one-time-tasks', selDept, selEmp, taskStatusFilter],
    queryFn: () => {
      const params = new URLSearchParams()
      if (selDept) params.set('department_id', String(selDept))
      if (selEmp) params.set('employee_id', String(selEmp))
      if (taskStatusFilter) params.set('status', taskStatusFilter)
      const q = params.toString()
      return api.get(`/hrm/one-time-tasks${q ? `?${q}` : ''}`).then(r => r.data)
    },
    enabled: tab === 'tasks',
  })
  const { data: hodPendingTasks = [] } = useQuery({
    queryKey: ['hrm-hod-pending-tasks', hodDept],
    queryFn: () => api.get(`/hrm/one-time-tasks?department_id=${hodDept}&status=Done`).then(r => r.data),
    enabled: tab === 'hod' && !!hodDept,
  })

  // ── Mutations ─────────────────────────────────────────────────────────────────
  const createDeptMut = useMutation({ mutationFn: (b: object) => api.post('/hrm/departments', b), onSuccess: () => { qc.invalidateQueries({ queryKey: ['hrm-depts'] }); setShowDeptForm(false); setDeptForm({ name: '', description: '', hod_name: '' }) } })
  const updateDeptMut = useMutation({ mutationFn: ({ id, data }: { id: number; data: object }) => api.patch(`/hrm/departments/${id}`, data), onSuccess: () => { qc.invalidateQueries({ queryKey: ['hrm-depts'] }); setEditDept(null) } })
  const createEmpMut = useMutation({
    mutationFn: (b: object) => api.post('/hrm/employees', b),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['hrm-emps'] })
      qc.invalidateQueries({ queryKey: ['hrm-all-emps'] })
      setShowEmpForm(false)
      setEmpForm({ name: '', emp_code: '', biometric_code: '', department_id: '', designation: '', phone: '', email: '', join_date: '', reports_to_employee_id: '' as any })
      setEmpNameSuggest([])
    },
    onError: (err: any) => alert(err?.response?.data?.detail || 'Could not save employee'),
  })
  const updateEmpMut = useMutation({ mutationFn: ({ id, data }: { id: number; data: object }) => api.patch(`/hrm/employees/${id}`, data), onSuccess: () => { qc.invalidateQueries({ queryKey: ['hrm-emps'] }); qc.invalidateQueries({ queryKey: ['hrm-all-emps'] }); setEditEmp(null) } })
  const deleteEmpMut = useMutation({ mutationFn: (id: number) => api.delete(`/hrm/employees/${id}`), onSuccess: () => { qc.invalidateQueries({ queryKey: ['hrm-emps'] }); qc.invalidateQueries({ queryKey: ['hrm-all-emps'] }) } })
  const announceAssignment = (wfStatus?: string) => {
    setAssignExtra(EMPTY_ASSIGN_EXTRA)
    if (wfStatus === 'pending_hod_review') alert("Sent to the employee's HOD for review. You can track it in Work Tracker.")
    else if (wfStatus === 'pending_employee_acceptance') alert('Sent to the employee for acceptance. You can track it in Work Tracker.')
  }
  const createRespMut = useMutation({
    mutationFn: (b: object) => api.post('/hrm/responsibilities', b),
    onSuccess: (res: any) => {
      announceAssignment(res?.data?.workflow_status)
      qc.invalidateQueries({ queryKey: ['hrm-assign'] })
      qc.invalidateQueries({ queryKey: ['hrm-assigned-by-me'] })
      qc.invalidateQueries({ queryKey: ['hrm-resps'] })
      qc.invalidateQueries({ queryKey: ['hrm-hod'] })
      setShowRespForm(false)
      setShowQuickResp(false)
      setAiParsed(null)
      setVoiceText('')
    },
    onError: (err: any) => alert(err?.response?.data?.detail || 'Could not assign responsibility'),
  })
  const updateRespMut = useMutation({
    mutationFn: ({ id, data }: { id: number; data: object }) => api.patch(`/hrm/responsibilities/${id}`, data),
    onSuccess: () => { qc.invalidateQueries({ queryKey: ['hrm-resps'] }); qc.invalidateQueries({ queryKey: ['hrm-hod'] }); setEditResp(null) },
  })
  const deleteRespMut = useMutation({ mutationFn: (id: number) => api.delete(`/hrm/responsibilities/${id}`), onSuccess: () => qc.invalidateQueries({ queryKey: ['hrm-resps'] }) })
  const markTaskMut = useMutation({
    mutationFn: (b: object) => api.post('/hrm/tasks/mark', b),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['hrm-hod'] })
      qc.invalidateQueries({ queryKey: ['hrm-perf'] })
      qc.invalidateQueries({ queryKey: ['hrm-employee-check'] })
      qc.invalidateQueries({ queryKey: ['hrm-dwr'] })
      setBlockedModal(null)
    },
    onError: (err: any) => {
      const msg = err?.response?.data?.detail
      if (msg) alert(msg)
    },
  })
  const reassignMut = useMutation({
    mutationFn: (b: { original_responsibility_id: number; to_employee_id?: number; reassignment_date?: string; date_from?: string; date_to?: string }) => {
      const payload: Record<string, unknown> = {
        original_responsibility_id: b.original_responsibility_id,
        date_from: b.date_from,
        date_to: b.date_to,
      }
      if (b.to_employee_id) payload.to_employee_id = b.to_employee_id
      if (b.date_from && b.date_to && b.date_from !== b.date_to) {
        return api.post('/hrm/tasks/reassign-range', payload)
      }
      return api.post('/hrm/tasks/reassign-day', {
        original_responsibility_id: b.original_responsibility_id,
        ...(b.to_employee_id ? { to_employee_id: b.to_employee_id } : {}),
        reassignment_date: b.reassignment_date || b.date_from || today(),
      })
    },
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['hrm-employee-check'] })
      setReassignTaskModal(null)
    },
    onError: (err: any) => alert(err?.response?.data?.detail || 'Reassignment failed'),
  })
  const approveLogMut = useMutation({
    mutationFn: ({ id, action, achievement_pct, notes }: { id: number; action: string; achievement_pct?: number; notes?: string }) =>
      api.post(`/hrm/tasks/logs/${id}/approve`, {
        action,
        notes: notes || '',
        ...(achievement_pct != null ? { achievement_pct } : {}),
      }),
    onSuccess: (_d, vars) => {
      qc.invalidateQueries({ queryKey: ['hrm-employee-check'] })
      qc.invalidateQueries({ queryKey: ['hrm-appraisal'] })
      qc.invalidateQueries({ queryKey: ['hrm-perf'] })
      qc.invalidateQueries({ queryKey: ['hrm-dwr'] })
      qc.invalidateQueries({ queryKey: ['hrm-pending-approvals'] })
      if (scope?.employee_id && vars?.id) {
        api.post(`/hrm/approvals/notifications/read?task_log_id=${vars.id}`).catch(() => {})
      }
    },
    onError: (err: any) => alert(err?.response?.data?.detail || 'Approval failed'),
  })
  const invalidateDwr = () => {
    qc.invalidateQueries({ queryKey: ['hrm-employee-check'] })
    qc.invalidateQueries({ queryKey: ['hrm-hod'] })
    qc.invalidateQueries({ queryKey: ['hrm-dwr'] })
  }
  const startRespMut = useMutation({
    mutationFn: ({ id, log_date }: { id: number; log_date: string }) =>
      api.post(`/hrm/tasks/${id}/start`, { log_date }),
    onSuccess: invalidateDwr,
    onError: (err: any) => alert(err?.response?.data?.detail || 'Could not start timer'),
  })
  const pauseRespMut = useMutation({
    mutationFn: ({ id, log_date }: { id: number; log_date: string }) =>
      api.post(`/hrm/tasks/${id}/pause`, { log_date }),
    onSuccess: invalidateDwr,
    onError: (err: any) => alert(err?.response?.data?.detail || 'Could not pause timer'),
  })
  const resumeRespMut = useMutation({
    mutationFn: ({ id, log_date }: { id: number; log_date: string }) =>
      api.post(`/hrm/tasks/${id}/resume`, { log_date }),
    onSuccess: invalidateDwr,
    onError: (err: any) => alert(err?.response?.data?.detail || 'Could not resume timer'),
  })
  const endRespMut = useMutation({
    mutationFn: ({ id, log_date, break_decision }: { id: number; log_date: string; title?: string; break_decision?: 'count' | 'deduct' }) =>
      api.post(`/hrm/tasks/${id}/end`, { log_date, break_decision }),
    onSuccess: (res, vars) => {
      if (res.data?.needs_break_confirmation) {
        setBreakPrompt({ kind: 'resp', id: vars.id, log_date: vars.log_date, title: vars.title || '', breaks: res.data.breaks || [] })
        return
      }
      setBreakPrompt(null)
      invalidateDwr()
    },
    onError: (err: any) => alert(err?.response?.data?.detail || 'Could not end timer'),
  })
  const manualRespTimeMut = useMutation({
    mutationFn: ({ id, log_date, started_at, ended_at }: { id: number; log_date: string; started_at: string; ended_at: string }) =>
      sendWithOverlapConfirm(resolve =>
        api.post(`/hrm/tasks/${id}/manual-time`, { log_date, started_at, ended_at, resolve_overlap: resolve })),
    onSuccess: (res) => {
      if (!res) return
      invalidateDwr()
      setDwrManualId(null)
    },
    onError: (err: any) => alert(err?.response?.data?.detail || 'Could not save time'),
  })
  const importRespMut = useMutation({
    mutationFn: (file: File) => {
      const fd = new FormData()
      fd.append('file', file)
      return api.post('/hrm/import/responsibilities', fd, { headers: { 'Content-Type': 'multipart/form-data' } })
    },
    onSuccess: (res) => {
      qc.invalidateQueries({ queryKey: ['hrm-resps'] })
      qc.invalidateQueries({ queryKey: ['hrm-hod'] })
      const { created, errors } = res.data
      alert(`Imported ${created} responsibility row(s)${res.data?.skipped ? ` · skipped ${res.data.skipped} duplicate(s)` : ''}.${errors?.length ? `\n\nIssues:\n${errors.slice(0, 8).join('\n')}` : ''}`)
    },
  })
  const importTaskMut = useMutation({
    mutationFn: (file: File) => {
      const fd = new FormData()
      fd.append('file', file)
      return api.post('/hrm/import/one-time-tasks', fd, { headers: { 'Content-Type': 'multipart/form-data' } })
    },
    onSuccess: (res) => {
      invalidateTaskMetrics()
      const { created, errors } = res.data
      alert(`Imported ${created} task row(s).${errors?.length ? `\n\nIssues:\n${errors.slice(0, 5).join('\n')}` : ''}`)
    },
  })
  const invalidateIssues = () => {
    qc.invalidateQueries({ queryKey: ['hrm-issues'] })
    qc.invalidateQueries({ queryKey: ['hrm-my-faults'] })
    qc.invalidateQueries({ queryKey: ['hrm-appraisal'] })
    qc.invalidateQueries({ queryKey: ['hrm-perf'] })
  }
  const createIssueMut = useMutation({
    mutationFn: (b: object) => api.post('/hrm/issues', b),
    onSuccess: () => {
      invalidateIssues()
      setShowIssueForm(false)
      setIssueForm({
        subject_user_id: '', employee_id: '', issue_type: 'General', severity: 'Minor',
        title: '', description: '', caused_by_user_id: '', caused_by_employee_id: '', status: 'Open',
        audio_url: '',
      })
    },
    onError: (e: any) => alert(e?.response?.data?.detail || 'Failed to create issue'),
  })
  const resolveIssueMut = useMutation({
    mutationFn: ({ id, res }: { id: number; res: string }) => api.patch(`/hrm/issues/${id}/resolve`, { resolution: res }),
    onSuccess: () => invalidateIssues(),
  })
  const updateIssueMut = useMutation({
    mutationFn: ({ id, data }: { id: number; data: object }) => api.patch(`/hrm/issues/${id}`, data),
    onSuccess: () => { invalidateIssues(); setEditIssue(null) },
    onError: (e: any) => alert(e?.response?.data?.detail || 'Update failed'),
  })
  const statusIssueMut = useMutation({
    mutationFn: ({ id, status, resolution }: { id: number; status: string; resolution?: string }) =>
      api.patch(`/hrm/issues/${id}/status`, { status, resolution: resolution || '' }),
    onSuccess: () => invalidateIssues(),
    onError: (e: any) => alert(e?.response?.data?.detail || 'Status change failed'),
  })
  const commentIssueMut = useMutation({
    mutationFn: ({ id, text }: { id: number; text: string }) =>
      api.post(`/hrm/issues/${id}/comments`, { comment_text: text }),
    onSuccess: () => { setIssueComment(''); invalidateIssues() },
  })
  const attachIssueMut = useMutation({
    mutationFn: ({ id, file_name }: { id: number; file_name: string }) =>
      api.post(`/hrm/issues/${id}/attachments`, { file_name }),
    onSuccess: () => { setIssueAttachmentName(''); invalidateIssues() },
  })

  const stopIssueVoice = () => {
    try { issueRecRef.current?.stop?.() } catch { /* ignore */ }
    setIssueListening(false)
  }

  const startIssueVoice = (target: 'title' | 'description', mode: 'append' | 'replace' = 'append') => {
    const SR = (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition
    if (!SR) {
      setIssueVoiceStatus('Speech recognition requires Chrome or Edge. Type manually.')
      api.post('/hrm/issues/voice-log', {
        transcript: '', target_field: target, status: 'failed',
        error_message: 'SpeechRecognition unsupported',
      }).catch(() => {})
      return
    }
    if (issueListening && issueRecRef.current) {
      stopIssueVoice()
      setIssueVoiceStatus('Paused')
      return
    }
    setIssueVoiceTarget(target)
    const recognition = new SR()
    recognition.lang = 'en-IN'
    recognition.continuous = true
    recognition.interimResults = true
    let finalChunk = ''
    recognition.onstart = () => {
      setIssueListening(true)
      setIssueVoiceStatus(`Listening for ${target}…`)
    }
    recognition.onend = () => {
      setIssueListening(false)
      if (finalChunk.trim()) {
        const apply = (prev: string) => {
          if (mode === 'replace' || !prev.trim()) return finalChunk.trim()
          return `${prev.trim()} ${finalChunk.trim()}`.trim()
        }
        setIssueForm(f => target === 'title'
          ? { ...f, title: apply(f.title) }
          : { ...f, description: apply(f.description) })
        if (editIssue) {
          setEditIssue((f: any) => target === 'title'
            ? { ...f, title: apply(f.title || '') }
            : { ...f, description: apply(f.description || '') })
        }
        api.post('/hrm/issues/voice-log', {
          transcript: finalChunk.trim(),
          target_field: target,
          status: 'success',
          issue_id: editIssue?.id || null,
        }).catch(() => {})
        setIssueVoiceStatus('Transcribed — edit freely')
      } else {
        setIssueVoiceStatus('Stopped')
      }
    }
    recognition.onerror = (ev: any) => {
      setIssueListening(false)
      setIssueVoiceStatus(`Voice error: ${ev?.error || 'failed'} — type manually`)
      api.post('/hrm/issues/voice-log', {
        transcript: finalChunk,
        target_field: target,
        status: 'failed',
        error_message: String(ev?.error || 'error'),
        issue_id: editIssue?.id || null,
      }).catch(() => {})
    }
    recognition.onresult = (e: any) => {
      let interim = ''
      for (let i = e.resultIndex; i < e.results.length; i++) {
        const t = e.results[i][0].transcript
        if (e.results[i].isFinal) finalChunk += `${t} `
        else interim += t
      }
      if (interim) setIssueVoiceStatus(`Listening… ${interim}`)
    }
    issueRecRef.current = recognition
    recognition.start()
  }

  const openIssueHistory = async (id: number) => {
    if (showHistoryId === id) {
      setShowHistoryId(null)
      return
    }
    const { data } = await api.get(`/hrm/issues/${id}/history`)
    setIssueHistory(data || [])
    setShowHistoryId(id)
  }

  const recordedByName = authUser?.full_name || authUser?.username || 'You'
  const canEditIssues = canEditAssignments
  const canChangeIssueStatus = canEditAssignments
  const invalidateTaskMetrics = () => {
    qc.invalidateQueries({ queryKey: ['hrm-one-time-tasks'] })
    qc.invalidateQueries({ queryKey: ['hrm-my-tasks'] })
    qc.invalidateQueries({ queryKey: ['hrm-hod-pending-tasks'] })
    qc.invalidateQueries({ queryKey: ['hrm-appraisal'] })
    qc.invalidateQueries({ queryKey: ['hrm-perf'] })
    qc.invalidateQueries({ queryKey: ['hrm-employee-check'] })
    qc.invalidateQueries({ queryKey: ['hrm-dwr'] })
  }
  const updateOneTimeTaskMut = useMutation({
    mutationFn: ({ id, data }: { id: number; data: object }) => api.patch(`/hrm/one-time-tasks/${id}`, data),
    onSuccess: () => { invalidateTaskMetrics(); setEditTask(null) },
  })
  const createOneTimeTaskMut = useMutation({
    mutationFn: (b: object) => api.post('/hrm/one-time-tasks', b),
    onSuccess: (res: any) => {
      announceAssignment(res?.data?.workflow_status)
      qc.invalidateQueries({ queryKey: ['hrm-assign'] })
      qc.invalidateQueries({ queryKey: ['hrm-assigned-by-me'] })
      invalidateTaskMetrics()
      setShowTaskForm(false)
      setShowQuickResp(false)
      setShowRespForm(false)
      setAiParsed(null)
      setVoiceText('')
      setTaskForm({
        employee_id: '', title: '', description: '', due_date: '', assigned_by: '', assigned_by_employee_id: '', priority: 'Medium',
        linked_to_employee_id: '',
      })
    },
    onError: (err: any) => alert(err?.response?.data?.detail || 'Could not assign task'),
  })
  const startOneTimeTaskMut = useMutation({
    mutationFn: (id: number) => api.post(`/hrm/one-time-tasks/${id}/start`),
    onSuccess: invalidateTaskMetrics,
    onError: (err: any) => alert(err?.response?.data?.detail || 'Could not start task'),
  })
  const pauseOneTimeTaskMut = useMutation({
    mutationFn: (id: number) => api.post(`/hrm/one-time-tasks/${id}/pause`),
    onSuccess: invalidateTaskMetrics,
    onError: (err: any) => alert(err?.response?.data?.detail || 'Could not pause task'),
  })
  const resumeOneTimeTaskMut = useMutation({
    mutationFn: (id: number) => api.post(`/hrm/one-time-tasks/${id}/resume`),
    onSuccess: invalidateTaskMetrics,
    onError: (err: any) => alert(err?.response?.data?.detail || 'Could not resume task'),
  })
  const completeOneTimeTaskMut = useMutation({
    mutationFn: ({ id, notes, break_decision, outcome, blocker_employee_id }: { id: number; notes: string; title?: string; break_decision?: 'count' | 'deduct'; outcome?: string; blocker_employee_id?: number }) =>
      api.post(`/hrm/one-time-tasks/${id}/complete`, { notes, break_decision, outcome: outcome || 'Done', blocker_employee_id }),
    onSuccess: (res, vars) => {
      setCompleteModal(null)
      setCompleteNotes('')
      if (res.data?.needs_break_confirmation) {
        setBreakPrompt({ kind: 'task', id: vars.id, notes: vars.notes, title: vars.title || '', breaks: res.data.breaks || [], outcome: vars.outcome, blocker_employee_id: vars.blocker_employee_id })
        return
      }
      setBreakPrompt(null)
      invalidateTaskMetrics()
    },
    onError: (err: any) => alert(err?.response?.data?.detail || 'Could not complete task'),
  })
  const unholdTaskMut = useMutation({
    mutationFn: (id: number) => api.post(`/hrm/one-time-tasks/${id}/unhold`),
    onSuccess: () => invalidateTaskMetrics(),
    onError: (err: any) => alert(err?.response?.data?.detail || 'Could not resume task'),
  })
  const approveOneTimeTaskMut = useMutation({
    mutationFn: ({ id, notes, achievement_pct }: { id: number; notes: string; achievement_pct: number }) =>
      api.post(`/hrm/one-time-tasks/${id}/approve`, { notes, achievement_pct }),
    onSuccess: () => {
      invalidateTaskMetrics()
      qc.invalidateQueries({ queryKey: ['hrm-pending-approvals'] })
      setApprovalModal(null)
      setApprovalNotes('')
      setApprovalPct('')
    },
  })
  const rejectOneTimeTaskMut = useMutation({
    mutationFn: ({ id, notes }: { id: number; notes: string }) =>
      api.post(`/hrm/one-time-tasks/${id}/reject`, { notes }),
    onSuccess: () => {
      invalidateTaskMetrics()
      qc.invalidateQueries({ queryKey: ['hrm-pending-approvals'] })
      setApprovalModal(null)
      setApprovalNotes('')
      setApprovalPct('')
    },
    onError: (err: any) => alert(err?.response?.data?.detail || 'Reject failed'),
  })
  const extendDeadlineMut = useMutation({
    mutationFn: ({ id, due_date }: { id: number; due_date: string }) =>
      api.post(`/hrm/one-time-tasks/${id}/extend-deadline`, { due_date }),
    onSuccess: () => {
      invalidateTaskMetrics()
      qc.invalidateQueries({ queryKey: ['hrm-pending-approvals'] })
    },
    onError: (err: any) => alert(err?.response?.data?.detail || 'Could not extend deadline'),
  })
  const cancelOneTimeTaskMut = useMutation({
    mutationFn: (id: number) => api.delete(`/hrm/one-time-tasks/${id}`),
    onSuccess: invalidateTaskMetrics,
  })
  const manualDurationMut = useMutation({
    mutationFn: ({ id, duration }: { id: number; duration: string }) =>
      api.post(`/hrm/one-time-tasks/${id}/manual-duration`, { duration }),
    onSuccess: () => {
      invalidateTaskMetrics()
      setManualTimeOpen(null)
      setManualTimeVal('')
    },
    onError: (err: any) => alert(err?.response?.data?.detail || 'Invalid time format'),
  })
  const submitAssign = (form: typeof quickResp) => {
    if (!form.employee_id || !form.title) return
    if (form.mode !== 'task' && !form.linked_to_employee_id && !scope?.employee_id) {
      alert('Accountable person is required')
      return
    }
    if (form.mandatory && !form.backup_employee_id) {
      alert('Backup person is required for mandatory responsibilities')
      return
    }
    if (form.backup_employee_id && +form.backup_employee_id === +form.employee_id) {
      alert('Backup person must be different from the assigned employee')
      return
    }
    const backupPayload = form.backup_employee_id
      ? { backup_employee_id: +form.backup_employee_id }
      : {}
    if (form.mode === 'task') {
      createOneTimeTaskMut.mutate({
        employee_id: +form.employee_id,
        title: form.title,
        description: form.description || '',
        due_date: form.due_date || '',
        assigned_by: form.added_by || '',
        assigned_by_employee_id: form.assigned_by_employee_id ? +form.assigned_by_employee_id : null,
        priority: form.priority || 'Medium',
        linked_to_employee_id: form.linked_to_employee_id ? +form.linked_to_employee_id : null,
        ...assignExtraPayload(assignExtra),
      })
    } else {
      const rule = SCHEDULE_RULE_FREQS.includes(form.frequency) ? (form.schedule_rule || '').trim() : ''
      if ((form.frequency === 'Weekly' || (form.frequency === 'Fortnightly' && !rule)) && !form.schedule_weekday) {
        alert('Select a weekday for Weekly/Fortnightly responsibilities (or set a Dynamic Schedule Rule for Fortnightly)')
        return
      }
      if (form.frequency === 'Twice a Week' && !weekdayPairValid(form.schedule_weekday)) {
        alert('Select two different weekdays for Twice a Week responsibilities')
        return
      }
      if (form.frequency === 'Monthly' && !rule && !(form.schedule_month_day > 0)) {
        alert('Select calendar day or a Dynamic Schedule Rule for Monthly responsibilities')
        return
      }
      if (form.frequency === 'Quarterly' && !(form.schedule_month > 0)) {
        alert('Select anchor month for Quarterly responsibilities')
        return
      }
      createRespMut.mutate({
        employee_id: +form.employee_id,
        department_id: form.department_id ? +form.department_id : null,
        title: form.title,
        description: form.description || '',
        frequency: form.frequency,
        category: form.category,
        added_by: form.added_by || '',
        assigned_by_employee_id: form.assigned_by_employee_id ? +form.assigned_by_employee_id : null,
        priority: form.priority || 'Medium',
        mandatory: !!form.mandatory,
        schedule_weekday: form.schedule_weekday || '',
        schedule_month_day: form.schedule_month_day || 0,
        schedule_month: form.schedule_month || 0,
        schedule_rule: rule,
        expected_time: form.expected_time || '',
        kpi_weightage: form.kpi_weightage === '' || form.kpi_weightage == null ? 0 : +form.kpi_weightage,
        linked_to_employee_id: form.linked_to_employee_id ? +form.linked_to_employee_id : null,
        ...backupPayload,
        ...assignExtraPayload(assignExtra),
      })
    }
  }

  const hodDeptEmployees = useMemo(
    () => (allEmps as any[]).filter((e: any) => !hodDept || e.department_id === hodDept),
    [allEmps, hodDept],
  )

  const { data: dashStats } = useQuery({
    queryKey: ['hrm-dash-stats'],
    queryFn: () => api.get('/hrm/dashboard-stats').then(r => r.data),
    enabled: tab === 'dashboard',
  })
  const { data: assignees = [] } = useQuery({
    queryKey: ['hrm-assignees'],
    queryFn: () => api.get('/hrm/assignees').then(r => r.data),
    staleTime: 60_000,
  })
  const { data: orgHierarchy } = useQuery({
    queryKey: ['hrm-hierarchy'],
    queryFn: () => api.get('/hrm/hierarchy').then(r => r.data),
    enabled: tab === 'hierarchy' && (canManageOrg || userRole === 'HOD'),
  })
  const { data: taskReport = [] } = useQuery({
    queryKey: ['hrm-task-report', reportDeptId, reportEmpId, fromDate, toDate],
    queryFn: () => {
      const p = new URLSearchParams({ from_date: fromDate, to_date: toDate })
      if (reportDeptId) p.set('department_id', String(reportDeptId))
      if (reportEmpId) p.set('employee_id', String(reportEmpId))
      return api.get(`/hrm/reports/tasks?${p}`).then(r => r.data)
    },
    enabled: tab === 'reports' && reportsSubTab === 'tasks',
  })

  const filteredResponsibilities = useMemo(() => {
    return (responsibilities as any[]).filter(r => {
      if (respTitleFilter && !String(r.title || '').toLowerCase().includes(respTitleFilter.toLowerCase())) return false
      if (respFreqFilter && r.frequency !== respFreqFilter) return false
      if (respPriorityFilter && (r.priority || 'Medium') !== respPriorityFilter) return false
      if (respAssignedByFilter && !String(r.added_by || '').toLowerCase().includes(respAssignedByFilter.toLowerCase())) return false
      return true
    })
  }, [responsibilities, respTitleFilter, respFreqFilter, respPriorityFilter, respAssignedByFilter])

  const filteredTasks = useMemo(() => {
    return (oneTimeTasks as any[]).filter(t => {
      if (taskTitleFilter && !String(t.title || '').toLowerCase().includes(taskTitleFilter.toLowerCase())) return false
      if (taskPriorityFilter && (t.priority || 'Medium') !== taskPriorityFilter) return false
      if (taskAssignedByFilter && !String(t.assigned_by || '').toLowerCase().includes(taskAssignedByFilter.toLowerCase())) return false
      return true
    }).sort((a, b) => {
      const order = { Critical: 0, High: 1, Medium: 2, Low: 3 } as Record<string, number>
      return (order[a.priority || 'Medium'] ?? 2) - (order[b.priority || 'Medium'] ?? 2)
    })
  }, [oneTimeTasks, taskTitleFilter, taskPriorityFilter, taskAssignedByFilter])

  const dayCheckFiltered = useMemo(() => {
    if (!dayCheck) return dayCheck
    const q = checkTitleFilter.trim().toLowerCase()
    const filterItems = (arr: any[]) => (arr || []).filter(i => !q || String(i?.title || '').toLowerCase().includes(q))
    return {
      ...dayCheck,
      worked_on: filterItems(dayCheck.worked_on),
      not_worked: filterItems(dayCheck.not_worked),
      other: filterItems(dayCheck.other),
      whenever_required: filterItems(dayCheck.whenever_required || []),
      additional_work: filterItems(dayCheck.additional_work || []),
      submitted_for_approval: filterItems(dayCheck.submitted_for_approval || []),
      one_time_tasks: filterItems(dayCheck.one_time_tasks || []),
      one_time_awaiting_approval: filterItems(dayCheck.one_time_awaiting_approval || []),
    }
  }, [dayCheck, checkTitleFilter])

  const openReassignModal = (task: { responsibility_id?: number; id?: number; title?: string; employee_id?: number }, date?: string) => {
    const rid = task.responsibility_id ?? task.id
    const d = date || checkDate || today()
    setReassignTaskModal(task)
    setReassignForm(f => ({
      ...f,
      original_responsibility_id: rid,
      date_from: d,
      date_to: d,
      reassignment_date: d,
    }))
  }

  const handleStatusSelect = (respId: number, logDate: string, status: string, item?: any) => {
    if (!status) return
    if (TIMED_STATUSES.includes(status) && !canEditAssignments) {
      const started = String(item?.started_at || '').trim()
      const active = Number(item?.active_seconds || 0)
      if (!started && active <= 0) {
        alert('Start time tracking before updating status (press ▶ Start, or enter Manual Time).')
        return
      }
    }
    if (status === 'Blocked') {
      setBlockedModal({ respId, date: logDate })
      setBlockedForm({ blocker_employee_id: '', blocker_reason: '', marked_by: '' })
      return
    }
    if (status === 'Missed') {
      const reason = window.prompt('Reason for Missed (required)')
      if (reason == null) return
      if (!reason.trim()) { alert('A reason is required for Missed'); return }
      markTaskMut.mutate({ responsibility_id: respId, log_date: logDate, status, remarks: reason.trim() })
      return
    }
    markTaskMut.mutate({ responsibility_id: respId, log_date: logDate, status })
  }

  const officeClosed = !canEditAssignments && !!dayCheck?.time_summary?.office_close
  const isOwnCheck = Number(scope?.employee_id) > 0 && Number(checkEmp) === Number(scope?.employee_id)
  const officeNotStarted = isOwnCheck && checkDate === todayIst() && !dayCheck?.time_summary?.office_start
  const officeGate = (fn: () => void) => () => {
    if (officeNotStarted) { alert(OFFICE_FIRST_MSG); return }
    fn()
  }

  const renderOneTimeCheck = (t: any) => {
    const ts = t.timer_status || (t.status === 'In Progress' && t.paused_at ? 'Paused' : t.status === 'In Progress' ? 'Active' : t.status === 'Done' || t.status === 'Approved' ? 'Completed' : 'Not Started')
    const timerLabel = ts === 'Paused' && Number(t.auto_paused) ? 'Auto-paused' : ts
    const isAssignee = Number(scope?.employee_id) > 0 && Number(checkEmp) === Number(scope?.employee_id)
    const canTime = isAssignee || canEditAssignments
    const activeMin = t.active_minutes ?? Math.floor(Number(t.active_seconds || 0) / 60)
    const pausedMin = t.paused_minutes ?? Math.floor(Number(t.paused_seconds || 0) / 60)
    const pri = String(t.priority || 'Medium')
    const isUrgent = /urgent|critical|high/i.test(pri)
    return (
      <div className={`flex-1 min-w-0 ${isUrgent ? 'rounded-lg -mx-1 px-1 py-0.5 bg-red-50/60' : ''}`}>
        <div className="flex flex-wrap items-center gap-1.5">
          <p className="font-medium text-sm text-gray-800">{t.title}</p>
          <span className={`text-[10px] font-semibold px-1.5 py-0.5 rounded ${priorityStyle(pri)}`}>{pri}</span>
          {ts === 'Active' && (
            <span className="text-[10px] font-bold px-1.5 py-0.5 rounded-full bg-blue-600 text-white">Working now</span>
          )}
        </div>
        {t.description && <p className="text-xs text-gray-400 mt-0.5">{t.description}</p>}
        <p className="text-xs text-gray-400">
          One-time · {t.status}{t.due_date ? ` · due ${t.due_date}` : ''}{t.assigned_by ? ` · by ${t.assigned_by}` : ''}
        </p>
        {t.employee_name && (
          <p className="text-xs text-gray-500 mt-0.5">Assigned: <b>{t.employee_name}</b></p>
        )}
        <LinkedPersonLine item={t} />
        <BackupPersonLine item={t} />
        <div className="mt-1.5 flex flex-wrap items-center gap-1.5">
          <span className={`text-[10px] font-semibold px-1.5 py-0.5 rounded-full ${timerBadgeClass(ts)}`}>{timerLabel}</span>
          <span className={`text-[10px] px-1.5 py-0.5 rounded-full font-medium ${oneTimeStatusStyle(t.status)}`}>{t.status}</span>
          <span className="text-[11px] text-gray-500">Start: {fmtDateTime(t.started_at)}</span>
          {t.paused_at && <span className="text-[11px] text-amber-700">Paused: {fmtDateTime(t.paused_at)}{Number(t.auto_paused) ? ' (auto)' : ''}</span>}
          <span className="text-[11px] text-gray-500">End: {fmtDateTime(t.completed_at || t.ended_at)}</span>
          <span className="text-[11px] font-semibold text-[#002B5B]">Active {fmtDuration(activeMin || t.duration_minutes)}</span>
          {t.day_work_seconds != null && Number(t.day_work_seconds) !== Number(t.total_work_seconds || 0) && (
            <span className="text-[11px] font-semibold text-teal-700" title="Only time worked on this date counts toward this date's working hours">
              This date {Number(t.day_work_seconds) >= 60 ? fmtDuration(Math.floor(Number(t.day_work_seconds) / 60)) : '0m'}
            </span>
          )}
          {pausedMin > 0 && <span className="text-[11px] text-amber-800">Paused {fmtDuration(pausedMin)}</span>}
          {t.has_manual_slots && <span className="text-[10px] px-1.5 py-0.5 rounded bg-yellow-100 text-yellow-800">✎ Manual edit</span>}
        </div>
        <SlotList
          slots={t.time_slots || []}
          canEdit={(isAssignee && t.status !== 'Approved') || canEditAssignments}
          target={{ entity_type: 'one_time', task_id: t.id }}
          onChanged={invalidateTaskMetrics}
        />
        {canTime && (
          <div className="mt-1.5 flex flex-wrap items-center gap-1.5">
            {(t.status === 'Pending' || t.status === 'Rejected') && !officeClosed && (
              <button type="button" className="text-xs px-2 py-0.5 bg-blue-600 text-white rounded" disabled={startOneTimeTaskMut.isPending} onClick={officeGate(() => startOneTimeTaskMut.mutate(t.id))}>▶ Start</button>
            )}
            {t.status === 'In Progress' && ts === 'Active' && (
              <>
                <button type="button" className="text-xs px-2 py-0.5 bg-amber-500 text-white rounded" disabled={pauseOneTimeTaskMut.isPending} onClick={() => pauseOneTimeTaskMut.mutate(t.id)}>⏸ Pause</button>
                <button type="button" className="text-xs px-2 py-0.5 bg-amber-700 text-white rounded" onClick={() => { setCompleteModal({ id: t.id, title: t.title }); setCompleteNotes('') }}>■ Complete</button>
              </>
            )}
            {t.status === 'In Progress' && ts === 'Paused' && (
              <>
                {!officeClosed && <button type="button" className="text-xs px-2 py-0.5 bg-blue-600 text-white rounded" disabled={resumeOneTimeTaskMut.isPending} onClick={officeGate(() => resumeOneTimeTaskMut.mutate(t.id))}>▶ Resume</button>}
                <button type="button" className="text-xs px-2 py-0.5 bg-amber-700 text-white rounded" onClick={() => { setCompleteModal({ id: t.id, title: t.title }); setCompleteNotes('') }}>■ Complete</button>
              </>
            )}
            {t.status === 'Done' && (
              <span className="text-[10px] text-amber-700">Awaiting HOD approval</span>
            )}
          </div>
        )}
      </div>
    )
  }

  const renderRespCheck = (i: any, opts?: { showMark?: boolean }) => {
    const showMark = opts?.showMark !== false
    const ts = i.timer_status || 'Not Started'
    const canTime = i.in_action_window !== false || canEditAssignments
    const canMark = showMark && (!i.marked || i.status === 'Pending' || canEditAssignments)
    const isAssignee = Number(scope?.employee_id) > 0 && Number(checkEmp) === Number(scope?.employee_id)
    const canPause = ts !== 'Completed'
    const canResume = ts === 'Paused'
    const canEnd = i.can_complete !== false && (ts === 'Active' || ts === 'In Progress' || ts === 'Paused')
    const endTimer = () => endRespMut.mutate({ id: i.responsibility_id, log_date: checkDate, title: i.title })
    const timeLocked = !!i.marked && i.status !== 'Pending'
    const openManual = () => {
      if (timeLocked && !canEditAssignments) { alert('Time cannot be edited after status has been submitted'); return }
      setDwrManualId(i.responsibility_id)
      setDwrManualStart(toDatetimeLocal(i.started_at))
      setDwrManualEnd(toDatetimeLocal(i.ended_at))
    }
    const activeMin = i.active_minutes ?? Math.floor(Number(i.active_seconds || 0) / 60)
    const pausedMin = i.paused_minutes ?? Math.floor(Number(i.paused_seconds || 0) / 60)
    return (
      <div className="flex-1 min-w-0">
        <p className="font-medium text-sm text-gray-800">{i.title}</p>
        <p className="text-xs text-gray-400">
          {i.frequency} · {i.status}{i.approval_status ? ` · ${i.approval_status}` : ''}{i.achievement_pct != null && i.achievement_pct !== '' ? ` · Achieved ${i.achievement_pct}%` : ''}{i.marked_by ? ` · ${i.marked_by}` : ''}{i.blocker_reason ? ` — ${i.blocker_reason}` : ''}
        </p>
        {i.cover_work && i.original_employee_name && (
          <p className="text-[10px] mt-0.5 text-amber-800">
            Cover for {i.original_employee_name}{i.assigned_by ? ` · ${i.assigned_by}` : ''} · time and performance count for you
          </p>
        )}
        {i.carried_forward && i.pending_since && (
          <p className="text-[10px] mt-0.5 inline-block px-1.5 py-0.5 rounded bg-red-100 text-red-800">
            ↻ Reassigned after rejection · Pending since {i.pending_since}
          </p>
        )}
        {i.hod_edited && (
          <p className="text-[10px] mt-0.5 inline-block px-1.5 py-0.5 rounded bg-blue-100 text-blue-800" title={i.hod_edited_at ? `Last edited ${i.hod_edited_at}` : ''}>
            Status corrected by {i.hod_edited_by || 'HOD'}{i.hod_edited_role ? ` (${i.hod_edited_role})` : ''} · was {i.hod_original_status || 'Pending'}
          </p>
        )}
        <LinkedPersonLine item={i} />
        <BackupPersonLine item={i} />
        <div className="mt-1.5 flex flex-wrap items-center gap-1.5">
          <span className={`text-[10px] font-semibold px-1.5 py-0.5 rounded-full ${timerBadgeClass(ts)}`}>{ts}</span>
          <span className="text-[11px] text-gray-500">Start: {fmtDateTime(i.started_at)}</span>
          {i.paused_at && <span className="text-[11px] text-amber-700">Paused: {fmtDateTime(i.paused_at)}</span>}
          <span className="text-[11px] text-gray-500">End: {fmtDateTime(i.ended_at)}</span>
          <span className="text-[11px] font-semibold text-[#002B5B]">Active {fmtDuration(activeMin || i.duration_minutes)}</span>
          {pausedMin > 0 && <span className="text-[11px] text-amber-800">Paused {fmtDuration(pausedMin)}</span>}
          {i.has_manual_slots && <span className="text-[10px] px-1.5 py-0.5 rounded bg-yellow-100 text-yellow-800">✎ Manual edit</span>}
        </div>
        {i.responsibility_id && (
          <SlotList
            slots={i.time_slots || []}
            canEdit={(isAssignee && canTime && !timeLocked) || canEditAssignments}
            target={{ entity_type: 'responsibility', responsibility_id: i.responsibility_id, log_date: checkDate }}
            onChanged={invalidateDwr}
          />
        )}
        {Array.isArray(i.daily_time) && i.daily_time.length > 0 && !i.time_slots?.length && (
          <p className="text-[10px] text-gray-500 mt-0.5">
            Daily: {i.daily_time.map((d: any) => `${d.date} ${d.active_minutes || 0}m`).join(' · ')}
          </p>
        )}
        {canTime && (
          <div className="mt-1.5 flex flex-wrap items-center gap-1.5">
            {ts === 'Not Started' && !officeClosed && (
              <button type="button" className="text-xs px-2 py-0.5 bg-blue-600 text-white rounded" onClick={officeGate(() => startRespMut.mutate({ id: i.responsibility_id, log_date: checkDate }))}>▶ Start</button>
            )}
            {(ts === 'Active' || ts === 'In Progress') && (
              <>
                <button type="button" disabled={!canPause || pauseRespMut.isPending} className="text-xs px-2 py-0.5 bg-amber-500 text-white rounded disabled:opacity-40" onClick={() => pauseRespMut.mutate({ id: i.responsibility_id, log_date: checkDate })}>⏸ Pause</button>
                <button type="button" disabled={!canEnd || endRespMut.isPending} title={!canEnd ? 'Task already completed' : ''} className="text-xs px-2 py-0.5 bg-amber-700 text-white rounded disabled:opacity-40" onClick={endTimer}>■ Complete</button>
              </>
            )}
            {ts === 'Paused' && (
              <>
                {!officeClosed && <button type="button" disabled={!canResume || resumeRespMut.isPending} className="text-xs px-2 py-0.5 bg-blue-600 text-white rounded disabled:opacity-40" onClick={officeGate(() => resumeRespMut.mutate({ id: i.responsibility_id, log_date: checkDate }))}>▶ Resume</button>}
                <button type="button" disabled={!canEnd || endRespMut.isPending} className="text-xs px-2 py-0.5 bg-amber-700 text-white rounded disabled:opacity-40" onClick={endTimer}>■ Complete</button>
              </>
            )}
            {dwrManualId === i.responsibility_id ? (
              <div className="flex flex-wrap items-center gap-1 w-full">
                <label className="text-[10px] text-gray-500">Start
                  <input type="datetime-local" value={dwrManualStart} onChange={e => setDwrManualStart(e.target.value)} className="ml-1 border rounded px-1 py-0.5 text-xs" />
                </label>
                <label className="text-[10px] text-gray-500">End
                  <input type="datetime-local" value={dwrManualEnd} onChange={e => setDwrManualEnd(e.target.value)} className="ml-1 border rounded px-1 py-0.5 text-xs" />
                </label>
                <button type="button" className="text-xs px-2 py-0.5 bg-green-700 text-white rounded" onClick={() => {
                  if (dwrManualStart && dwrManualEnd && dwrManualEnd < dwrManualStart) {
                    alert('End time cannot be earlier than start time')
                    return
                  }
                  manualRespTimeMut.mutate({
                    id: i.responsibility_id,
                    log_date: checkDate,
                    started_at: dwrManualStart ? dwrManualStart.replace('T', ' ') : '',
                    ended_at: dwrManualEnd ? dwrManualEnd.replace('T', ' ') : '',
                  })
                }}>Save time</button>
                <button type="button" className="text-xs text-gray-500" onClick={() => setDwrManualId(null)}>Cancel</button>
              </div>
            ) : (
              canEditAssignments && (
                <button type="button" className="text-[10px] text-blue-600 underline" onClick={openManual}>Manual time</button>
              )
            )}
          </div>
        )}
        {i.approval_status === 'Pending' && isAssignee && (
          <p className="text-[10px] text-indigo-700 mt-1">Awaiting approval from {i.linked_to_employee_name || 'the person who assigned this'}</p>
        )}
        {i.approval_status === 'Clarification' && isAssignee && (
          <div className="mt-1 space-y-1">
            <p className="text-[10px] text-amber-800">Clarification asked. {i.remarks}</p>
            <button type="button" className="text-[10px] px-2 py-0.5 bg-amber-600 text-white rounded" onClick={() => {
              const reply = window.prompt('Your reply')
              if (!reply || !reply.trim() || !i.task_log_id) return
              api.post(`/hrm/tasks/logs/${i.task_log_id}/clarification-reply`, { resolution: reply.trim() })
                .then(() => { invalidateDwr(); qc.invalidateQueries({ queryKey: ['hrm-pending-approvals'] }) })
                .catch((err: any) => alert(err?.response?.data?.detail || 'Could not send the reply'))
            }}>Send reply</button>
          </div>
        )}
        {canMark && (
          <select
            defaultValue=""
            onChange={e => {
              const val = e.target.value
              if (!val) return
              handleStatusSelect(i.responsibility_id, checkDate, val, i)
              e.target.value = ''
            }}
            className="mt-1.5 text-xs border rounded px-1.5 py-1 bg-white"
          >
            <option value="">Mark status…</option>
            {TASK_LOG_STATUSES.map(st => <option key={st} value={st}>{st}</option>)}
          </select>
        )}
      </div>
    )
  }

  const deptName = (id: any) => (depts as any[]).find(d => d.id === id)?.name || '—'

  const ALL_TABS: [Tab, string][] = [
    ['dashboard', `📊 ${t(lang, 'dashboard')}`],
    ['check', `🔎 ${t(lang, 'check')}`],
    ['approvals', `✅ Approvals`],
    ['tracker', `🧭 Work Tracker`],
    ['employees', `👥 ${t(lang, 'employees')}`],
    ['responsibilities', `📋 ${t(lang, 'responsibilities')}`],
    ['tasks', `✅ ${t(lang, 'tasks')}`],
    ['hierarchy', `🏛 ${t(lang, 'hierarchy')}`],
    ['hod', `🏢 ${t(lang, 'hod')}`],
    ['issues', `⚠️ Faults`],
    ['performance', `📈 ${t(lang, 'performance')}`],
    ['reports', `📑 Reports`],
  ]

  const TABS = useMemo(() => {
    let tabs = ALL_TABS.filter(([k]) => k !== 'performance') // performance lives under Reports
    if (!canViewDashboard) {
      tabs = tabs.filter(([k]) => k !== 'dashboard')
    }
    if (!canViewEmployeeList) {
      tabs = tabs.filter(([k]) => k !== 'employees')
    }
    if (!canUseEmployeeCheck) {
      tabs = tabs.filter(([k]) => k !== 'check')
    }
    if (!canManageOrg && userRole !== 'HOD') {
      tabs = tabs.filter(([k]) => k !== 'hierarchy')
    }
    if (scopeLevel === 'self') {
      tabs = tabs.filter(([k]) => ['check', 'approvals', 'tracker', 'responsibilities', 'tasks', 'issues', 'reports'].includes(k) || (canViewDashboard && k === 'dashboard'))
      // Employees never see dashboard (canViewDashboard false for Employee)
      tabs = tabs.filter(([k]) => k !== 'dashboard')
    }
    return tabs
  }, [scopeLevel, canViewEmployeeList, canUseEmployeeCheck, canViewDashboard, canManageOrg, userRole, lang])

  useEffect(() => {
    if (isEmployeeScope) setCheckDate(today())
    if (isHodSelfCheck && scope?.employee_id) {
      setCheckEmp(scope.employee_id)
      setCheckDate(today())
    }
  }, [isEmployeeScope, isHodSelfCheck, scope?.employee_id])

  useEffect(() => {
    if (!TABS.some(([k]) => k === tab)) setTab(TABS[0]?.[0] || 'dashboard')
  }, [TABS, tab])

  const scopeHint =
    scopeLevel === 'self'
      ? 'You see only your own responsibilities, tasks, issues, and appraisal.'
      : scopeLevel === 'department'
        ? 'You see your department team only (not the org-wide employees list).'
        : null

  const pickerEmps = useMemo(() => {
    const rows = (pickersEmps as any[]).length ? (pickersEmps as any[]) : (allEmps as any[])
    if (isEmployeeScope && scope?.employee_id) {
      // Keep self for "my check"; Linked To / Backup use pickersEmpsFull below
      return rows.filter((e: any) => e.id === scope.employee_id)
    }
    return rows
  }, [pickersEmps, allEmps, isEmployeeScope, scope?.employee_id])
  const teamEmps = useMemo(() => {
    // Employees (and HODs) can assign to anyone in the org except themselves
    const rows = isEmployeeScope
      ? ((pickersEmps as any[]).length ? (pickersEmps as any[]) : (allEmps as any[]))
      : pickerEmps
    return rows.filter((e: any) => !((isHodSelfCheck || isEmployeeScope) && Number(e.id) === Number(scope?.employee_id)))
  }, [pickerEmps, pickersEmps, allEmps, isEmployeeScope, isHodSelfCheck, scope?.employee_id])

  /** Full peer list for Linked To + Backup Person (never limited to self-only). */
  const assignPickers = useMemo(() => {
    const rows = (pickersEmps as any[]).length ? (pickersEmps as any[]) : (allEmps as any[])
    return rows
  }, [pickersEmps, allEmps])

  const assigneeOptions = useMemo(() => {
    const names = new Set<string>()
    const opts: { name: string; employee_id: number | null }[] = []
    for (const a of assignees as any[]) {
      const n = (a.name || a.username || '').trim()
      if (n && !names.has(n)) {
        names.add(n)
        opts.push({ name: n, employee_id: a.employee_id ? Number(a.employee_id) : null })
      }
    }
    if (authUser?.full_name && !names.has(authUser.full_name)) {
      opts.unshift({ name: authUser.full_name, employee_id: scope?.employee_id ? Number(scope.employee_id) : null })
    }
    if (authUser?.username && !names.has(authUser.username)) {
      opts.push({ name: authUser.username, employee_id: scope?.employee_id ? Number(scope.employee_id) : null })
    }
    return opts
  }, [assignees, authUser, scope?.employee_id])

  const setAssignedBy = (form: 'resp' | 'task' | 'quick', name: string) => {
    const hit = assigneeOptions.find(o => o.name === name)
    const eid = hit?.employee_id || ''
    if (form === 'resp') setRespForm(f => ({ ...f, added_by: name, assigned_by_employee_id: eid }))
    else if (form === 'task') setTaskForm(f => ({ ...f, assigned_by: name, assigned_by_employee_id: eid }))
    else setQuickResp(f => ({ ...f, added_by: name, assigned_by_employee_id: eid }))
  }

  const startIssueAudio = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true })
      const rec = new MediaRecorder(stream)
      issueAudioChunks.current = []
      rec.ondataavailable = (e) => { if (e.data.size) issueAudioChunks.current.push(e.data) }
      rec.onstop = () => {
        const blob = new Blob(issueAudioChunks.current, { type: 'audio/webm' })
        const url = URL.createObjectURL(blob)
        setAudioPreview(url)
        setIssueForm(f => ({ ...f, audio_url: url }))
        stream.getTracks().forEach(tr => tr.stop())
      }
      issueAudioRecRef.current = rec
      rec.start()
      setIssueVoiceStatus('Recording audio…')
    } catch {
      setIssueVoiceStatus('Microphone access denied')
    }
  }
  const stopIssueAudio = () => {
    issueAudioRecRef.current?.stop()
    setIssueVoiceStatus('Audio ready for attachment / playback')
  }
  void startIssueAudio
  void stopIssueAudio

  const searchEmpNames = async (q: string) => {
    setEmpForm(f => ({ ...f, name: q }))
    if (q.trim().length < 2) { setEmpNameSuggest([]); return }
    try {
      const res = await api.get('/hrm/employees/autocomplete', { params: { q } })
      setEmpNameSuggest(res.data || [])
    } catch { setEmpNameSuggest([]) }
  }

  return (
    <div className="space-y-4">
      <AssignmentMandatoryActionGate employeeId={scope?.employee_id} />
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold text-gray-800">{t(lang, 'title')}</h1>
          <p className="text-sm text-gray-500">
            {t(lang, 'subtitle')}
            {scopeHint && <span className="block text-amber-700 mt-1">{scopeHint}</span>}
          </p>
        </div>
        <div className="flex items-center gap-2">
          <span className="text-xs text-gray-500">{t(lang, 'lang')}</span>
          <button type="button" onClick={() => setLangPersist('en')}
            className={`text-xs px-2 py-1 rounded border ${lang === 'en' ? 'bg-[#002B5B] text-white' : 'bg-white'}`}>EN</button>
          <button type="button" onClick={() => setLangPersist('hi')}
            className={`text-xs px-2 py-1 rounded border ${lang === 'hi' ? 'bg-[#002B5B] text-white' : 'bg-white'}`}>हिं</button>
        </div>
      </div>

      <div className="hrm-sticky-tabs flex flex-wrap gap-1 bg-gray-100 p-1 rounded-lg shadow-sm">
        {TABS.map(([key, label]) => (
          <button key={key} onClick={() => setTab(key)}
            className={`px-3 py-1.5 rounded-md text-xs font-medium transition-colors ${tab === key ? 'bg-white text-[#002B5B] shadow-sm' : 'text-gray-500 hover:text-gray-700'}`}>
            {label}
            {key === 'approvals' && (pendingApprovals?.pending?.length || 0) + (pendingApprovals?.assignment_reviews?.length || 0) > 0 && (
              <span className="ml-1 inline-flex items-center justify-center min-w-[1.1rem] h-4 px-1 rounded-full bg-indigo-600 text-white text-[10px]">
                {(pendingApprovals?.pending?.length || 0) + (pendingApprovals?.assignment_reviews?.length || 0)}
              </span>
            )}
            {key === 'tracker' && trackerBadge > 0 && (
              <span className="ml-1 inline-flex items-center justify-center min-w-[1.1rem] h-4 px-1 rounded-full bg-indigo-600 text-white text-[10px]">
                {trackerBadge}
              </span>
            )}
          </button>
        ))}
      </div>

      {!!scope?.employee_id && <MyAttendancePunch />}

      {/* ── DASHBOARD ── */}
      {tab === 'dashboard' && (
        <div className="space-y-4">
          {(dashStats?.department_count ?? 0) > 0 || (dashStats?.total_employees ?? 0) > 0 ? (
            <div className="grid grid-cols-2 md:grid-cols-3 gap-3">
              <div className="bg-white rounded-xl p-4 border shadow-sm">
                <p className="text-2xl font-bold text-blue-600">{dashStats?.department_count ?? (depts as any[]).length}</p>
                <p className="text-xs text-gray-500 mt-1 font-semibold">{t(lang, 'departments')}</p>
              </div>
              <div className="bg-white rounded-xl p-4 border shadow-sm">
                <p className="text-2xl font-bold text-purple-600">{dashStats?.total_employees ?? (allEmps as any[]).length}</p>
                <p className="text-xs text-gray-500 mt-1 font-semibold">{t(lang, 'totalEmployees')}</p>
              </div>
              <div className="bg-white rounded-xl p-4 border shadow-sm md:col-span-1 col-span-2">
                <p className="text-xs text-gray-500 font-semibold mb-1">{t(lang, 'hodInfo')}</p>
                <ul className="text-sm space-y-0.5 max-h-24 overflow-auto">
                  {((dashStats?.hods) || (depts as any[]).map((d: any) => ({ department: d.name, hod_name: d.hod_name }))).slice(0, 8).map((h: any, i: number) => (
                    <li key={i}><span className="font-medium">{h.department || h.department_name}</span>: {h.hod_name || '—'}</li>
                  ))}
                </ul>
              </div>
            </div>
          ) : null}

          {isEmployeeScope && dayCheck && (
            <div className="bg-white rounded-xl border overflow-hidden">
              <div className="px-4 py-3 bg-teal-700 text-white flex justify-between items-center">
                <h3 className="font-semibold">Today — worked vs not worked</h3>
                <button onClick={() => setTab('check')} className="text-xs bg-white/20 px-2 py-1 rounded">Open full check</button>
              </div>
              <div className="grid md:grid-cols-2 divide-y md:divide-y-0 md:divide-x">
                <div className="p-4">
                  <p className="text-xs font-semibold text-green-700 mb-2">Worked on ({dayCheck.worked_on?.length || 0})</p>
                  {(dayCheck.worked_on || []).length === 0 ? <p className="text-xs text-gray-400">Nothing marked Done/Partial yet.</p> : (
                    <ul className="space-y-1.5">{(dayCheck.worked_on || []).map((i: any) => (
                      <li key={i.responsibility_id} className="text-sm flex gap-2"><span>{statusLabel(i.status)}</span><span>{i.title}</span></li>
                    ))}</ul>
                  )}
                </div>
                <div className="p-4">
                  <p className="text-xs font-semibold text-red-700 mb-2">Not worked / pending ({dayCheck.not_worked?.length || 0})</p>
                  {(dayCheck.not_worked || []).length === 0 ? <p className="text-xs text-gray-400">All clear.</p> : (
                    <ul className="space-y-1.5">{(dayCheck.not_worked || []).map((i: any) => (
                      <li key={i.responsibility_id} className="text-sm flex gap-2"><span>{statusLabel(i.status)}</span><span>{i.title}</span></li>
                    ))}</ul>
                  )}
                </div>
              </div>
            </div>
          )}

          {/* My Tasks — employee dashboard */}
          {isEmployeeScope && (
            <div className="bg-white rounded-xl border overflow-hidden">
              <div className="px-4 py-3 bg-[#002B5B] text-white flex justify-between items-center">
                <h3 className="font-semibold">✅ My Tasks</h3>
                <span className="text-xs text-blue-200">Start → Done → HOD approval</span>
              </div>
              {(myTasks as any[]).filter((t: any) => t.status !== 'Approved').length === 0 ? (
                <p className="text-center text-gray-400 py-8 text-sm">No active tasks assigned.</p>
              ) : (
                <div className="divide-y">
                  {(myTasks as any[]).filter((t: any) => t.status !== 'Approved').map((t: any) => (
                    <div key={t.id} className="px-4 py-3 flex flex-wrap items-start justify-between gap-3">
                      <div className="min-w-0 flex-1">
                        <p className="font-medium text-gray-800">{t.title}</p>
                        {t.description && <p className="text-xs text-gray-400">{t.description}</p>}
                        <div className="flex flex-wrap gap-2 mt-1 text-xs text-gray-500">
                          <span>Due: {t.due_date || '—'}</span>
                          <span>Time: {fmtDuration(t.duration_minutes)}</span>
                          {t.started_at && <span>Started {fmtDateTime(t.started_at)}</span>}
                        </div>
                      </div>
                      <div className="flex items-center gap-2">
                        <span className={`text-xs px-2 py-0.5 rounded-full font-medium ${oneTimeStatusStyle(t.status)}`}>{t.status}</span>
                        {(t.status === 'Pending' || t.status === 'Rejected') && (
                          <button onClick={() => startOneTimeTaskMut.mutate(t.id)} className="text-xs px-3 py-1.5 bg-blue-600 text-white rounded-lg">Start</button>
                        )}
                        {t.status === 'In Progress' && (
                          <button onClick={() => { setCompleteModal({ id: t.id, title: t.title }); setCompleteNotes('') }}
                            className="text-xs px-3 py-1.5 bg-amber-500 text-white rounded-lg">Done</button>
                        )}
                        {t.status === 'Done' && <span className="text-xs text-amber-700">Awaiting HOD approval</span>}
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}

          {/* Voice Add */}
          {canAssignTasks && (
          <div className="bg-gradient-to-r from-[#002B5B] to-blue-700 rounded-xl p-4 text-white">
            <div className="flex items-center justify-between mb-3">
              <div>
                <h3 className="font-bold">🎙️ Speak</h3>
                <p className="text-blue-200 text-xs mt-0.5">Choose what to record. Fill the fields yourself, or speak the details after the form opens. Nothing is saved until you confirm.</p>
              </div>
              <button type="button" onClick={() => { setSpeakOpen(true); setSpeakKind('') }}
                className="px-4 py-2 rounded-xl font-bold text-sm bg-white text-[#002B5B] hover:bg-blue-50">
                🎙️ Speak
              </button>
            </div>
            {speakOpen && (
              <div className="flex flex-wrap gap-2 mb-3">
                <button type="button" className="px-3 py-1.5 rounded-lg bg-white text-[#002B5B] text-xs font-semibold" onClick={() => { playBeep(); setSpeakKind('task'); setQuickResp(f => ({ ...f, mode: 'task' })); setShowQuickResp(true) }}>Assign Task</button>
                <button type="button" className="px-3 py-1.5 rounded-lg bg-white text-[#002B5B] text-xs font-semibold" onClick={() => { playBeep(); setSpeakKind('responsibility'); setQuickResp(f => ({ ...f, mode: 'responsibility' })); setShowQuickResp(true) }}>Assign Responsibility</button>
                <button type="button" className="px-3 py-1.5 rounded-lg bg-white text-[#002B5B] text-xs font-semibold" onClick={() => { playBeep(); setSpeakKind('fault'); setShowQuickResp(false); setSpeakFault({ employee_id: '', title: '', issue_type: 'General', severity: 'Minor' }) }}>Raise Fault</button>
              </div>
            )}
            {speakKind === 'fault' && (
              <div className="bg-white rounded-lg p-3 text-gray-800 text-sm space-y-2 mb-2">
                <p className="text-xs font-semibold text-[#002B5B]">Raise Fault</p>
                <div className="grid grid-cols-2 gap-2">
                  <select value={speakFault.employee_id} onChange={e => setSpeakFault(f => ({ ...f, employee_id: e.target.value }))} className="border rounded px-2 py-1 text-xs">
                    <option value="">Employee</option>
                    {(allEmps as any[]).map((e: any) => <option key={e.id} value={e.id}>{e.name}</option>)}
                  </select>
                  <input value={speakFault.title} onChange={e => setSpeakFault(f => ({ ...f, title: e.target.value }))} placeholder="Fault" className="border rounded px-2 py-1 text-xs" />
                  <select value={speakFault.issue_type} onChange={e => setSpeakFault(f => ({ ...f, issue_type: e.target.value }))} className="border rounded px-2 py-1 text-xs">
                    {ISSUE_TYPES.map(t => <option key={t}>{t}</option>)}
                  </select>
                  <select value={speakFault.severity} onChange={e => setSpeakFault(f => ({ ...f, severity: e.target.value }))} className="border rounded px-2 py-1 text-xs">
                    {['Minor', 'Moderate', 'Major'].map(s => <option key={s}>{s}</option>)}
                  </select>
                </div>
                <div className="flex gap-2">
                  <button type="button" className="px-2 py-1 border rounded text-xs" onClick={startListening}>{isListening ? 'Listening…' : aiParsing ? 'Reading…' : 'Speak details'}</button>
                  <button type="button" disabled={!speakFault.employee_id || !speakFault.title || createIssueMut.isPending}
                    className="px-2 py-1 bg-red-600 text-white rounded text-xs disabled:opacity-50"
                    onClick={() => createIssueMut.mutate({
                      employee_id: +speakFault.employee_id,
                      title: speakFault.title,
                      issue_type: speakFault.issue_type,
                      severity: speakFault.severity,
                      status: 'Pending',
                    })}>Record</button>
                </div>
              </div>
            )}
            {voiceText && (
              <div className="bg-white/10 rounded-lg px-3 py-2 text-sm mb-2">
                <p className="text-blue-200 text-xs">Heard:</p>
                <p className="text-white font-medium">"{voiceText}"</p>
              </div>
            )}
            {aiParsed && (
              <div className="bg-white rounded-lg p-3 text-gray-800 text-sm space-y-2">
                <p className="font-semibold text-[#002B5B] text-xs uppercase">✅ Parsed — please confirm:</p>
                <div className="grid grid-cols-2 gap-2 text-xs">
                  <div><span className="text-gray-500">Item Type:</span> <b>{aiParsed.mode === 'task' ? 'Task' : 'Responsibility'}</b></div>
                  <div><span className="text-gray-500">Employee:</span> <b>{aiParsed.employee_name || '—'}</b></div>
                  <div className="col-span-2"><span className="text-gray-500">Title:</span> <b>{aiParsed.title || '—'}</b></div>
                  {aiParsed.mode === 'responsibility' ? (
                    <div><span className="text-gray-500">Frequency:</span> <b>{aiParsed.frequency}</b></div>
                  ) : (
                    <div><span className="text-gray-500">Due Date:</span> <b>{aiParsed.due_date || '—'}</b></div>
                  )}
                </div>
                {!aiParsed.employee_id && <p className="text-amber-600 text-xs">⚠️ Employee not matched — select below</p>}
                <div className="flex gap-2 flex-wrap">
                  <button onClick={() => submitAssign(quickResp)}
                    disabled={createRespMut.isPending || createOneTimeTaskMut.isPending || !quickResp.employee_id || !quickResp.title}
                    className="px-3 py-1.5 bg-green-600 text-white rounded-lg text-xs font-medium disabled:opacity-50">
                    {(createRespMut.isPending || createOneTimeTaskMut.isPending) ? 'Saving…' : '✅ Save'}
                  </button>
                  <button onClick={() => setShowQuickResp(!showQuickResp)} className="px-3 py-1.5 border border-gray-300 rounded-lg text-xs bg-white">✏️ Edit</button>
                  <button onClick={() => { setAiParsed(null); setVoiceText('') }} className="px-3 py-1.5 border border-gray-300 rounded-lg text-xs bg-white">✕</button>
                </div>
              </div>
            )}
          </div>
          )}

          {/* Quick form */}
          {canAssignTasks && showQuickResp && (
            <div className="bg-white rounded-xl border p-4 space-y-3">
              <div className="flex items-center justify-between">
                <h3 className="font-semibold text-gray-700">Assignment Details</h3>
                <button type="button" className="text-xs px-2 py-1 border rounded" onClick={startListening}>{isListening ? 'Listening…' : 'Speak details'}</button>
              </div>
              <div className="grid grid-cols-2 md:grid-cols-3 gap-3">
                <div><label className="text-xs text-gray-500">Item Type *</label>
                  <select value={quickResp.mode} onChange={e => setQuickResp(f => ({ ...f, mode: e.target.value as 'responsibility' | 'task' }))}
                    className="w-full border rounded px-2 py-1.5 text-sm mt-1">
                    <option value="responsibility">Responsibility (recurring)</option>
                    <option value="task">Task (one-time)</option>
                  </select>
                </div>
                <div><label className="text-xs text-gray-500">Employee *</label>
                  <select value={quickResp.employee_id} onChange={e => setQuickResp(f => ({ ...f, employee_id: e.target.value }))}
                    className="w-full border rounded px-2 py-1.5 text-sm mt-1">
                    <option value="">Select</option>
                    {(allEmps as any[]).map((e: any) => <option key={e.id} value={e.id}>{e.name} — {e.department_name || '—'}</option>)}
                  </select>
                </div>
                <div className="col-span-2"><label className="text-xs text-gray-500">Title *</label>
                  <input value={quickResp.title} onChange={e => setQuickResp(f => ({ ...f, title: e.target.value }))}
                    className="w-full border rounded px-2 py-1.5 text-sm mt-1" /></div>
                <div className="col-span-2"><label className="text-xs text-gray-500">Description</label>
                  <input value={quickResp.description} onChange={e => setQuickResp(f => ({ ...f, description: e.target.value }))}
                    className="w-full border rounded px-2 py-1.5 text-sm mt-1" placeholder="Optional details" /></div>
                {quickResp.mode === 'responsibility' ? (
                  <>
                    <div><label className="text-xs text-gray-500">Frequency</label>
                      <select value={quickResp.frequency} onChange={e => setQuickResp(f => ({ ...f, frequency: e.target.value }))}
                        className="w-full border rounded px-2 py-1.5 text-sm mt-1">
                        {FREQUENCIES.map(f => <option key={f}>{f}</option>)}
                      </select>
                    </div>
                    {quickResp.frequency === 'Twice a Week' && (
                      <WeekdayPairInput value={quickResp.schedule_weekday} onChange={v => setQuickResp(f => ({ ...f, schedule_weekday: v }))} />
                    )}
                    {(quickResp.frequency === 'Weekly' || quickResp.frequency === 'Fortnightly') && (
                      <div><label className="text-xs text-gray-500">Weekday *</label>
                        <select value={quickResp.schedule_weekday} onChange={e => setQuickResp(f => ({ ...f, schedule_weekday: e.target.value }))}
                          className="w-full border rounded px-2 py-1.5 text-sm mt-1">
                          <option value="">Select</option>
                          {WEEKDAYS.map(d => <option key={d}>{d}</option>)}
                        </select>
                      </div>
                    )}
                    {quickResp.frequency === 'Monthly' && (
                      <div><label className="text-xs text-gray-500">Day of month *</label>
                        <input type="number" min={1} max={31} value={quickResp.schedule_month_day || ''} onChange={e => setQuickResp(f => ({ ...f, schedule_month_day: +e.target.value }))}
                          className="w-full border rounded px-2 py-1.5 text-sm mt-1" />
                      </div>
                    )}
                    {SCHEDULE_RULE_FREQS.includes(quickResp.frequency) && (
                      <ScheduleRuleInput value={quickResp.schedule_rule} onChange={v => setQuickResp(f => ({ ...f, schedule_rule: v }))} />
                    )}
                    {quickResp.frequency === 'Quarterly' && (
                      <div><label className="text-xs text-gray-500">Anchor month *</label>
                        <select value={quickResp.schedule_month || ''} onChange={e => setQuickResp(f => ({ ...f, schedule_month: +e.target.value }))}
                          className="w-full border rounded px-2 py-1.5 text-sm mt-1">
                          <option value="">Select</option>
                          {MONTHS.map(m => <option key={m.value} value={m.value}>{m.label}</option>)}
                        </select>
                      </div>
                    )}
                    <div><label className="text-xs text-gray-500">Category</label>
                      <select value={quickResp.category} onChange={e => setQuickResp(f => ({ ...f, category: e.target.value }))}
                        className="w-full border rounded px-2 py-1.5 text-sm mt-1">
                        {CATEGORIES.map(c => <option key={c}>{c}</option>)}
                      </select>
                    </div>
                    <div><label className="text-xs text-gray-500">Accountable person *</label>
                      <select value={quickResp.linked_to_employee_id} onChange={e => setQuickResp(f => ({ ...f, linked_to_employee_id: e.target.value }))}
                        className="w-full border rounded px-2 py-1.5 text-sm mt-1">
                        <option value="">Select accountable person</option>
                        {(allEmps as any[]).map((e: any) => <option key={e.id} value={e.id}>{e.name}</option>)}
                      </select>
                    </div>
                    <div><label className="text-xs text-gray-500">Backup person{quickResp.mandatory ? ' *' : ''}</label>
                      <select value={quickResp.backup_employee_id} onChange={e => setQuickResp(f => ({ ...f, backup_employee_id: e.target.value }))}
                        className="w-full border rounded px-2 py-1.5 text-sm mt-1">
                        <option value="">Select backup…</option>
                        {assignPickers.filter((e: any) => String(e.id) !== String(quickResp.employee_id)).map((e: any) => <option key={e.id} value={e.id}>{e.name}</option>)}
                      </select>
                    </div>
                    <div><label className="text-xs text-gray-500">{t(lang, 'mandatory')}</label>
                      <select value={quickResp.mandatory ? 'yes' : 'no'} onChange={e => setQuickResp(f => ({ ...f, mandatory: e.target.value === 'yes' }))}
                        className="w-full border rounded px-2 py-1.5 text-sm mt-1">
                        <option value="no">{t(lang, 'no')}</option>
                        <option value="yes">{t(lang, 'yes')}</option>
                      </select>
                    </div>
                    <div><label className="text-xs text-gray-500">Expected Time <span className="text-gray-400">(optional)</span></label>
                      <input value={quickResp.expected_time} onChange={e => setQuickResp(f => ({ ...f, expected_time: e.target.value }))}
                        placeholder="e.g. 30 or 1:00" className="w-full border rounded px-2 py-1.5 text-sm mt-1" />
                    </div>
                    <div><label className="text-xs text-gray-500">KPI Weightage %</label>
                      <input type="number" min={0} max={100} step="0.1" value={quickResp.kpi_weightage}
                        onChange={e => setQuickResp(f => ({ ...f, kpi_weightage: e.target.value }))}
                        className="w-full border rounded px-2 py-1.5 text-sm mt-1" />
                    </div>
                  </>
                ) : (
                  <div><label className="text-xs text-gray-500">Due Date</label>
                    <input type="date" value={quickResp.due_date} onChange={e => setQuickResp(f => ({ ...f, due_date: e.target.value }))}
                      className="w-full border rounded px-2 py-1.5 text-sm mt-1" /></div>
                )}
                <div><label className="text-xs text-gray-500">{t(lang, 'assignedBy')}</label>
                  <select value={quickResp.added_by} onChange={e => setAssignedBy('quick', e.target.value)}
                    className="w-full border rounded px-2 py-1.5 text-sm mt-1">
                    <option value="">Select</option>
                    {assigneeOptions.map(o => <option key={o.name} value={o.name}>{o.name}</option>)}
                  </select>
                </div>
                <div><label className="text-xs text-gray-500">{t(lang, 'priority')}</label>
                  <select value={quickResp.priority} onChange={e => setQuickResp(f => ({ ...f, priority: e.target.value }))}
                    className="w-full border rounded px-2 py-1.5 text-sm mt-1">
                    {PRIORITIES.map(pr => <option key={pr}>{pr}</option>)}
                  </select>
                </div>
              </div>
              <div className="flex gap-2">
                <button onClick={() => submitAssign(quickResp)}
                  disabled={createRespMut.isPending || createOneTimeTaskMut.isPending || !quickResp.employee_id || !quickResp.title}
                  className="px-4 py-2 bg-[#002B5B] text-white rounded-lg text-sm disabled:opacity-50">
                  {(createRespMut.isPending || createOneTimeTaskMut.isPending) ? 'Saving…' : '✅ Assign'}
                </button>
                <button onClick={() => setShowQuickResp(false)} className="px-4 py-2 border rounded-lg text-sm">Cancel</button>
              </div>
            </div>
          )}

          {/* Departments */}
          <div className="bg-white rounded-xl border p-4">
            <div className="flex justify-between items-center mb-3">
              <h3 className="font-semibold text-gray-700">Departments</h3>
              {canManageOrg && (
              <button onClick={() => setShowDeptForm(true)} className="px-3 py-1.5 bg-[#002B5B] text-white rounded-lg text-xs font-medium">+ Add</button>
              )}
            </div>
            {showDeptForm && (
              <div className="grid grid-cols-3 gap-3 mb-3 bg-blue-50 p-3 rounded-lg">
                {[['name','Dept Name *'],['hod_name','HOD Name'],['description','Description']].map(([k,l]) => (
                  <div key={k}><label className="text-xs text-gray-500">{l}</label>
                    <input value={(deptForm as any)[k]} onChange={e => setDeptForm(f => ({ ...f, [k]: e.target.value }))}
                      className="w-full border rounded px-2 py-1.5 text-sm mt-1" /></div>
                ))}
                <div className="flex gap-2 items-end">
                  <button onClick={() => createDeptMut.mutate(deptForm)} disabled={!deptForm.name} className="px-3 py-1.5 bg-[#002B5B] text-white rounded text-sm">Save</button>
                  <button onClick={() => setShowDeptForm(false)} className="px-3 py-1.5 border rounded text-sm">Cancel</button>
                </div>
              </div>
            )}
            <div className="grid grid-cols-2 md:grid-cols-3 gap-3">
              {(depts as any[]).map(d => (
                <div key={d.id} className="border rounded-lg p-3">
                  {editDept?.id === d.id ? (
                    <div className="space-y-2">
                      <input value={editDept.name} onChange={e => setEditDept((x: any) => ({ ...x, name: e.target.value }))} className="w-full border rounded px-2 py-1 text-sm" placeholder="Dept name" />
                      <input value={editDept.hod_name} onChange={e => setEditDept((x: any) => ({ ...x, hod_name: e.target.value }))} className="w-full border rounded px-2 py-1 text-sm" placeholder="HOD name" />
                      <div className="flex gap-1">
                        <button onClick={() => updateDeptMut.mutate({ id: d.id, data: editDept })} className="px-2 py-0.5 bg-green-600 text-white rounded text-xs">Save</button>
                        <button onClick={() => setEditDept(null)} className="px-2 py-0.5 border rounded text-xs">Cancel</button>
                      </div>
                    </div>
                  ) : (
                    <>
                      <p className="font-semibold text-sm">{d.name}</p>
                      <p className="text-xs text-gray-500">HOD: {d.hod_name || '—'}</p>
                      {canManageOrg && (
                      <button onClick={() => setEditDept({ id: d.id, name: d.name, hod_name: d.hod_name || '' })} className="text-xs text-blue-600 mt-1">✏️ Edit</button>
                      )}
                    </>
                  )}
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* ── EMPLOYEE CHECK ── */}
      {tab === 'check' && (
        <div className="space-y-4">
          <div className="flex items-center gap-3 flex-wrap">
            {!(isEmployeeScope || isHodSelfCheck) ? (
              <select
                value={checkEmp}
                onChange={e => setCheckEmp(e.target.value ? +e.target.value : '')}
                className="border rounded-lg px-3 py-1.5 text-sm min-w-[14rem]"
              >
                <option value="">Select Employee</option>
                {pickerEmps.map((e: any) => (
                  <option key={e.id} value={e.id}>{e.name} — {e.department_name || '—'}{e.designation ? ` · ${e.designation}` : ''}</option>
                ))}
              </select>
            ) : (
              <span className="text-sm font-medium text-gray-700">Your daily check · {checkDate}</span>
            )}
            {!(isEmployeeScope || isHodSelfCheck) && (
              <input type="date" value={checkDate} onChange={e => setCheckDate(e.target.value)} className="border rounded-lg px-3 py-1.5 text-sm" />
            )}
            {!(isEmployeeScope || isHodSelfCheck) && (
              <button onClick={() => setCheckDate(today())} className="text-xs px-2 py-1.5 border rounded-lg text-gray-600">Today</button>
            )}
            <input
              value={checkTitleFilter}
              onChange={e => setCheckTitleFilter(e.target.value)}
              placeholder="🔍 Search title…"
              className="border rounded-lg px-3 py-1.5 text-sm min-w-[12rem]"
            />
            <button onClick={() => setShowDailyGuide(v => !v)} className="text-xs px-3 py-1.5 border border-teal-700 text-teal-800 rounded-lg ml-auto">
              {showDailyGuide ? 'Hide daily guide' : 'Daily guide (Harsh / Sanjay)'}
            </button>
          </div>

          {/* Verifier actions for other employees' work live only under the Approvals tab.
              Own-work "Awaiting approval" labels on Employee Check remain below. */}

          {!!scope?.employee_id && Array.isArray(pendingApprovals?.notifications) && pendingApprovals.notifications.filter((n: any) => !n.is_read).length > 0 && isEmployeeScope && (
            <div className="bg-amber-50 border border-amber-200 rounded-xl p-3 text-xs text-amber-900">
              {(pendingApprovals.notifications as any[]).filter(n => !n.is_read).slice(0, 3).map((n: any) => (
                <p key={n.id}>{n.message}</p>
              ))}
            </div>
          )}

          {showDailyGuide && (
            <div className="bg-slate-50 border rounded-xl p-4 text-sm space-y-4">
              <div>
                <h4 className="font-semibold text-[#002B5B]">Harsh (IT Admin) — daily</h4>
                <ol className="list-decimal ml-5 mt-1 space-y-1 text-gray-700 text-xs">
                  <li>Open HRM → Employee Check (auto-loads you if logged in as Harsh).</li>
                  <li>Morning: complete systems check → mark <b>Done</b> on HOD View / ask Admin to open your dept grid.</li>
                  <li>Through the day: update IT tickets + HRM task statuses; mark SLA + preventive maintenance.</li>
                  <li>Before leaving: EOD report Done; confirm nothing left Pending on Check tab.</li>
                  <li>Weekly: documentation. Monthly: one improvement initiative.</li>
                </ol>
              </div>
              <div>
                <h4 className="font-semibold text-[#002B5B]">Sanjay (Sales Head) — daily</h4>
                <ol className="list-decimal ml-5 mt-1 space-y-1 text-gray-700 text-xs">
                  <li>Open HRM → Employee Check for Sanjay Sodani.</li>
                  <li>10:00–10:30: sales vs target → mark Sales performance monitoring Done.</li>
                  <li>10:30: team meeting → mark Team management Done.</li>
                  <li>Marketplace + growth blocks → mark those Done/Partial with notes if needed.</li>
                  <li>Escalation-only coordination: mark Done only if you stayed out of ops work (or Partial/Blocked with reason).</li>
                  <li>Before leaving: submit outcome DSR → mark DSR Done. Weekly: promotional initiative.</li>
                </ol>
              </div>
              <p className="text-xs text-gray-500">Manager: select employee + date here to see Worked on vs Not worked. Unmarked daily tasks auto-mark as Missed at IST day end.</p>
            </div>
          )}

          {!checkEmp && <p className="text-center text-gray-400 py-8 text-sm">Select an employee to see what they worked on and what they did not.</p>}
          {checkEmp && dayCheckLoading && !dayCheck && <p className="text-center text-gray-400 py-8 text-sm">Loading…</p>}
          {dayCheck && (
            <div className="space-y-4">
              <div className="bg-teal-800 text-white rounded-xl p-4 flex flex-wrap justify-between gap-3">
                <div>
                  <h3 className="font-bold text-lg">{dayCheck.employee?.name}</h3>
                  <p className="text-teal-100 text-sm">{dayCheck.employee?.department_name} · {dayCheck.employee?.designation || '—'}</p>
                  <p className="text-teal-200 text-xs mt-1">Check date: {dayCheck.check_date} · this screen is the Daily Work Report (DWR)</p>
                </div>
                <div className="text-right">
                  <p className="text-3xl font-bold">{dayCheck?.summary?.completion_pct ?? 0}%</p>
                  <p className="text-teal-200 text-xs">Daily completion</p>
                  <p className="text-teal-100 text-xs mt-1">
                    Done {dayCheck?.summary?.daily_done ?? 0} · Partial {dayCheck?.summary?.daily_partial ?? 0} · Pending {dayCheck?.summary?.daily_pending ?? 0} · Missed {dayCheck?.summary?.daily_missed ?? 0}
                  </p>
                </div>
              </div>

              <OfficeTimeBar
                employeeId={Number(checkEmp)}
                summary={dayCheck.time_summary}
                isToday={dayCheck.check_date === todayIst()}
                canAct={(Number(scope?.employee_id) > 0 && Number(checkEmp) === Number(scope?.employee_id)) || canEditAssignments}
                onChanged={() => { invalidateDwr(); invalidateTaskMetrics(); qc.invalidateQueries({ queryKey: ['hrm-working-hours'] }) }}
                onOpenApprovals={() => setTab('approvals')}
              />
              {dayCheck.on_leave && (
                <div className="bg-slate-100 border border-slate-300 rounded-xl px-4 py-2 text-sm text-slate-700">
                  🏖 On approved leave for {dayCheck.check_date}. Pending items are hidden; mandatory responsibilities are covered by their Backup Person.
                </div>
              )}

              <div className="grid md:grid-cols-2 gap-4">
                {(dayCheckFiltered?.submitted_for_approval?.length || 0) > 0 && (
                  <div className="bg-white rounded-xl border overflow-hidden md:col-span-2">
                    <div className="px-4 py-2.5 bg-indigo-600 text-white font-semibold text-sm">Submitted for approval ({dayCheckFiltered?.submitted_for_approval?.length || 0})</div>
                    <ul className="divide-y">
                      {withFrequencyHeadings(dayCheckFiltered?.submitted_for_approval || [], (i: any) => (
                        <li key={`sub-${i.responsibility_id}`} className="px-4 py-3">
                          <div className="flex items-start gap-2">
                            <span className={`mt-0.5 inline-flex w-6 h-6 items-center justify-center rounded-full text-xs ${statusBg(i.status)}`}>{statusLabel(i.status)}</span>
                            {renderRespCheck(i, { showMark: false })}
                          </div>
                        </li>
                      ), 'sub')}
                    </ul>
                  </div>
                )}
                <div className="bg-white rounded-xl border overflow-hidden">
                  <div className="px-4 py-2.5 bg-green-600 text-white font-semibold text-sm">Worked on ({(dayCheckFiltered?.worked_on || []).filter((i: any) => i.approval_status !== 'Pending').length || 0})</div>
                  {(dayCheckFiltered?.worked_on || []).filter((i: any) => i.approval_status !== 'Pending').length === 0 ? (
                    <p className="p-4 text-sm text-gray-400">No approved Done/Partial marks for this date yet.</p>
                  ) : (
                    <ul className="divide-y">
                      {withFrequencyHeadings((dayCheckFiltered?.worked_on || []).filter((i: any) => i.approval_status !== 'Pending'), (i: any) => (
                        <li key={i.responsibility_id} className="px-4 py-3">
                          <div className="flex items-start gap-2">
                            <span className={`mt-0.5 inline-flex w-6 h-6 items-center justify-center rounded-full text-xs ${statusBg(i.status)}`}>{statusLabel(i.status)}</span>
                            {renderRespCheck(i, { showMark: canEditAssignments })}
                          </div>
                        </li>
                      ), 'worked')}
                    </ul>
                  )}
                </div>
                <div className="bg-white rounded-xl border overflow-hidden">
                  <div className="px-4 py-2.5 bg-red-600 text-white font-semibold text-sm">Not worked / pending ({dayCheckFiltered?.not_worked?.length || 0})</div>
                  {(dayCheckFiltered?.not_worked || []).length === 0 ? (
                    <p className="p-4 text-sm text-gray-400">Nothing pending or missed — good.</p>
                  ) : (
                    <ul className="divide-y">
                      {withFrequencyHeadings(dayCheckFiltered?.not_worked || [], (i: any) => (
                        <li key={i.responsibility_id} className="px-4 py-3">
                          <div className="flex items-start gap-2">
                            <span className={`mt-0.5 inline-flex w-6 h-6 items-center justify-center rounded-full text-xs ${statusBg(i.status)}`}>{statusLabel(i.status)}</span>
                            {renderRespCheck(i)}
                          </div>
                        </li>
                      ), 'pending')}
                    </ul>
                  )}
                </div>
              </div>

              {((dayCheckFiltered?.additional_work || []).length > 0) && (
                <div className="bg-white rounded-xl border overflow-hidden">
                  <div className="px-4 py-2.5 bg-amber-700 text-white font-semibold text-sm">
                    Additional Work (Leave / HOD cover) ({dayCheckFiltered?.additional_work?.length || 0})
                  </div>
                  <p className="px-4 pt-2 text-[11px] text-amber-900/80">Use Start/Pause like your own work — time, DWR and performance count for you.</p>
                  <ul className="divide-y">
                    {(dayCheckFiltered?.additional_work || []).map((i: any) => (
                      <li key={i.clone_id} className="px-4 py-3 flex items-start gap-2">
                        <span className={`mt-0.5 inline-flex w-6 h-6 items-center justify-center rounded-full text-xs ${statusBg(i.status)}`}>{statusLabel(i.status)}</span>
                        {renderRespCheck(i)}
                      </li>
                    ))}
                  </ul>
                </div>
              )}

              {((dayCheckFiltered?.whenever_required || []).length > 0) && (
                <div className="bg-white rounded-xl border overflow-hidden">
                  <div className="px-4 py-2.5 bg-slate-700 text-white font-semibold text-sm">
                    Daily Tasks — Whenever Required ({dayCheckFiltered?.whenever_required?.length || 0})
                  </div>
                  <p className="px-4 pt-2 text-[11px] text-gray-500">Use N/A when not required (no performance impact). Mark Done/Partial when actually performed.</p>
                  <ul className="divide-y">
                    {(dayCheckFiltered?.whenever_required || []).map((i: any) => (
                      <li key={i.responsibility_id} className="px-4 py-3">
                        <div className="flex items-start gap-2">
                          <span className={`mt-0.5 inline-flex w-6 h-6 items-center justify-center rounded-full text-xs ${statusBg(i.status)}`}>{statusLabel(i.status)}</span>
                          {renderRespCheck(i)}
                        </div>
                      </li>
                    ))}
                  </ul>
                </div>
              )}

              {((dayCheckFiltered?.one_time_tasks || []).length > 0 || (dayCheckFiltered?.one_time_awaiting_approval || []).length > 0) && (
                <div className="bg-white rounded-xl border overflow-hidden">
                  <div className="px-4 py-2.5 bg-[#002B5B] text-white font-semibold text-sm flex flex-wrap items-center justify-between gap-2">
                    <span>One-Time Tasks ({(dayCheckFiltered?.one_time_tasks || []).length + (dayCheckFiltered?.one_time_awaiting_approval || []).length})</span>
                    <span className="text-[11px] font-normal text-blue-200">Same controls as Responsibilities · starting pauses other active work</span>
                  </div>
                  <ul className="divide-y">
                    {(dayCheckFiltered?.one_time_tasks || []).map((t: any) => (
                      <li key={t.id} className="px-4 py-3">
                        <div className="flex items-start gap-2">
                          <span className={`mt-0.5 inline-flex w-6 h-6 items-center justify-center rounded-full text-xs ${
                            t.timer_status === 'Active' ? 'bg-blue-100 text-blue-800' :
                            t.timer_status === 'Paused' ? 'bg-amber-100 text-amber-900' :
                            t.status === 'Rejected' ? 'bg-red-100 text-red-700' :
                            'bg-gray-100 text-gray-600'
                          }`}>
                            {t.timer_status === 'Active' ? '▶' : t.timer_status === 'Paused' ? '⏸' : t.status === 'Rejected' ? '↩' : '○'}
                          </span>
                          {renderOneTimeCheck(t)}
                        </div>
                      </li>
                    ))}
                    {(dayCheckFiltered?.one_time_awaiting_approval || []).map((t: any) => (
                      <li key={`await-${t.id}`} className="px-4 py-3">
                        <div className="flex items-start gap-2">
                          <span className="mt-0.5 inline-flex w-6 h-6 items-center justify-center rounded-full text-xs bg-amber-100 text-amber-800">✓</span>
                          {renderOneTimeCheck(t)}
                        </div>
                      </li>
                    ))}
                  </ul>
                </div>
              )}

              <p className="text-xs text-gray-500">
                To mark statuses: open <button type="button" className="underline text-teal-800" onClick={() => {
                  const emp = (allEmps as any[]).find((e: any) => e.id === checkEmp)
                  if (emp?.department_id) { setHodDept(emp.department_id); setHodEmp(checkEmp as number); setFromDate(checkDate); setToDate(checkDate); setTab('hod') }
                }}>HOD View</button> for this employee&apos;s department, or use Appraisal for the period score.
              </p>
            </div>
          )}
        </div>
      )}

      {/* ── APPROVALS (Linked Person inbox) ── */}
      {tab === 'approvals' && (() => {
        const pending = (pendingApprovals?.pending || []) as any[]
        const empIds = Array.from(new Set(pending.map(p => Number(p.assignee_employee_id)).filter(Boolean)))
        const empName = (id: number) => pending.find(p => Number(p.assignee_employee_id) === id)?.assignee_name || `Employee #${id}`
        const filtered = pending.filter(p => {
          if (approvalEmpFilter && Number(p.assignee_employee_id) !== Number(approvalEmpFilter)) return false
          if (approvalTypeFilter === 'Tasks' && p.kind === 'responsibility') return false
          if (approvalTypeFilter === 'Responsibilities' && p.kind !== 'responsibility') return false
          if (approvalStatusFilter && String(p.status || '') !== approvalStatusFilter) return false
          const wd = String(p.log_date || p.due_date || '').slice(0, 10)
          if (approvalDateFrom && wd && wd < approvalDateFrom) return false
          if (approvalDateTo && wd && wd > approvalDateTo) return false
          return true
        })
        const fmtDur = (sec: number) => {
          const s = Math.max(0, Number(sec) || 0)
          const h = Math.floor(s / 3600); const m = Math.floor((s % 3600) / 60)
          return h ? `${h}h ${m}m` : `${m}m`
        }
        return (
        <div className="space-y-4">
          <div className="flex items-center justify-between gap-2 flex-wrap">
            <div>
              <h3 className="font-semibold text-gray-800">Approval bucket</h3>
              <p className="text-xs text-gray-500">Approve finished work with achieved %, or extend a one-time deadline that was missed. Verification requests for other employees appear only here.</p>
            </div>
            {(pendingApprovals?.unread || 0) > 0 && (
              <button
                type="button"
                className="text-xs text-indigo-700 underline"
                onClick={() => api.post('/hrm/approvals/notifications/read').then(() => refetchPendingApprovals())}
              >
                Mark notifications read
              </button>
            )}
          </div>
          <div className="bg-white rounded-xl border p-3 flex flex-wrap gap-2 text-xs items-center">
            <span className="font-semibold text-gray-500">Filters:</span>
            <select value={approvalEmpFilter} onChange={e => setApprovalEmpFilter(e.target.value)} className="border rounded px-2 py-1">
              <option value="">All Employees</option>
              {empIds.map(id => <option key={id} value={id}>{empName(id)}</option>)}
            </select>
            <select value={approvalTypeFilter} onChange={e => setApprovalTypeFilter(e.target.value)} className="border rounded px-2 py-1">
              <option value="">Work Type: All</option>
              <option value="Tasks">Tasks</option>
              <option value="Responsibilities">Responsibilities</option>
            </select>
            <select value={approvalStatusFilter} onChange={e => setApprovalStatusFilter(e.target.value)} className="border rounded px-2 py-1">
              <option value="">Status: all</option>
              {Array.from(new Set(pending.map(p => String(p.status || '')).filter(Boolean))).map(s => <option key={s}>{s}</option>)}
            </select>
            <label className="text-gray-500">From
              <input type="date" value={approvalDateFrom} onChange={e => setApprovalDateFrom(e.target.value)} className="ml-1 border rounded px-1 py-1" />
            </label>
            <label className="text-gray-500">To
              <input type="date" value={approvalDateTo} onChange={e => setApprovalDateTo(e.target.value)} className="ml-1 border rounded px-1 py-1" />
            </label>
            <button type="button" className="px-2 py-1 border rounded text-gray-600"
              onClick={() => { setApprovalEmpFilter(''); setApprovalTypeFilter(''); setApprovalStatusFilter(''); setApprovalDateFrom(''); setApprovalDateTo('') }}>
              Clear Filters
            </button>
            <button type="button" className="px-2 py-1 border rounded text-gray-600" onClick={() => refetchPendingApprovals()}>Refresh</button>
          </div>
          <AssignmentReviewList rows={pendingApprovals?.assignment_reviews || []} />
          {filtered.length === 0 ? (
            <p className="text-sm text-gray-400 py-8 text-center">No tasks awaiting your approval.</p>
          ) : (
            <div className="space-y-3">
              {filtered.map((p: any) => {
                const rowKey = `${p.kind || 'responsibility'}-${p.task_log_id || p.task_id}`
                const isDeadline = p.kind === 'deadline'
                const isOneTime = p.kind === 'one_time'
                const open = approvalDetailKey === rowKey
                return (
                  <div key={rowKey} className="bg-white border border-indigo-100 rounded-lg px-3 py-3 space-y-2">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="min-w-0">
                        <p className="text-sm font-medium text-gray-900">{p.title}</p>
                        <p className="text-xs text-gray-500">
                          {p.assignee_name}
                          {isDeadline
                            ? ` · deadline ${p.due_date} · ${p.status} · needs a new deadline`
                            : ` · ${p.log_date || p.due_date || ''} · ${p.status} · Awaiting approval`}
                          {p.frequency ? ` · ${p.frequency}` : ''}
                          {p.work_seconds || p.actual_working_time ? ` · worked ${fmtDur(p.actual_working_time || p.work_seconds)}` : ''}
                          {p.kpi_weightage ? ` · weight ${p.kpi_weightage}%` : ''}
                        </p>
                      </div>
                      <div className="flex items-center gap-1 flex-wrap">
                        <button type="button" className="text-xs px-2 py-1 border rounded text-indigo-700"
                          onClick={() => setApprovalDetailKey(open ? null : rowKey)}>
                          {open ? 'Hide details' : 'View details'}
                        </button>
                        {isDeadline ? (
                          <>
                            <input type="date" value={extendDue[p.task_id] || ''} onChange={e => setExtendDue(prev => ({ ...prev, [p.task_id]: e.target.value }))} className="border rounded px-1 py-1 text-xs" />
                            <button type="button" className="text-xs px-2 py-1 bg-indigo-700 text-white rounded" onClick={() => {
                              const due = extendDue[p.task_id]
                              if (!due || (p.due_date && due <= String(p.due_date).slice(0, 10))) { alert('Pick a deadline later than the current one'); return }
                              extendDeadlineMut.mutate({ id: p.task_id, due_date: due })
                            }}>Extend deadline</button>
                          </>
                        ) : (
                          <>
                            {String(p.status) !== 'N/A' && String(p.completion_status || '') !== 'N/A' && (
                              <label className="text-[10px] text-gray-500">Achieved %
                                <input type="number" min={0} max={100} value={inboxPct[rowKey] ?? ''} onChange={e => setInboxPct(prev => ({ ...prev, [rowKey]: e.target.value }))} className="ml-1 w-16 border rounded px-1 py-1 text-xs" />
                              </label>
                            )}
                            <button type="button" className="text-xs px-2 py-1 bg-green-700 text-white rounded" onClick={() => {
                              const na = String(p.status) === 'N/A' || String(p.completion_status || '') === 'N/A'
                              const n = na ? 0 : achievedPctOrNull(inboxPct[rowKey])
                              if (!na && n == null) return
                              if (isOneTime) approveOneTimeTaskMut.mutate({ id: p.task_id, notes: '', achievement_pct: na ? 0 : (n as number) })
                              else approveLogMut.mutate({ id: p.task_log_id, action: 'Approved', ...(na || n == null ? {} : { achievement_pct: n }) })
                            }}>Approve</button>
                            <button type="button" className="text-xs px-2 py-1 bg-red-700 text-white rounded" onClick={() => {
                              const reason = window.prompt('Rejection reason (required)')
                              if (reason == null) return
                              if (!String(reason).trim()) { alert('Enter a rejection reason'); return }
                              if (isOneTime) rejectOneTimeTaskMut.mutate({ id: p.task_id, notes: String(reason).trim() })
                              else approveLogMut.mutate({ id: p.task_log_id, action: 'Cancelled', notes: String(reason).trim() })
                            }}>Reject</button>
                            {!isOneTime && (
                              <button type="button" className="text-xs px-2 py-1 border border-amber-600 text-amber-800 rounded" onClick={() => {
                                const q = window.prompt('Question for the employee')
                                if (!q || !q.trim()) return
                                approveLogMut.mutate({ id: p.task_log_id, action: 'Clarification', notes: q.trim() })
                              }}>Request Clarification</button>
                            )}
                          </>
                        )}
                      </div>
                    </div>
                    {open && (
                      <div className="bg-slate-50 border rounded-lg p-3 text-xs space-y-2 text-gray-700">
                        <p><b>Employee:</b> {p.assignee_name}</p>
                        <p><b>Task/Responsibility:</b> {p.title}</p>
                        {p.description && <p><b>Description:</b> {p.description}</p>}
                        <p><b>Frequency / Date:</b> {p.frequency || 'One-time'} · {p.log_date || p.due_date || '—'}</p>
                        <p><b>Submitted status:</b> {p.status} · {p.approval_status || 'Pending'}</p>
                        {(p.remarks || p.message) && <p><b>Notes:</b> {p.remarks || p.message}</p>}
                        <p><b>Weightage %:</b> {p.kpi_weightage ?? '—'} · <b>Expected time:</b> {p.expected_time || '—'}</p>
                        <p><b>Actual working time:</b> {fmtDur(p.actual_working_time || p.work_seconds || 0)}</p>
                        {Array.isArray(p.time_slots) && p.time_slots.length > 0 && (
                          <div>
                            <b>Time slots:</b>
                            <ul className="mt-1 space-y-0.5">
                              {p.time_slots.map((s: any, i: number) => (
                                <li key={i}>{s.start_at || '—'} → {s.end_at || '—'} · {fmtDur(s.duration_seconds || 0)}{s.notes ? ` · ${s.notes}` : ''}</li>
                              ))}
                            </ul>
                          </div>
                        )}
                        {Array.isArray(p.rejection_history) && p.rejection_history.length > 0 && (
                          <div>
                            <b>Previous rejection history:</b>
                            <ul className="mt-1 space-y-0.5">
                              {p.rejection_history.map((h: any, i: number) => (
                                <li key={i}>{h.log_date || h.approved_at || '—'} · {h.approval_status || h.status} · {h.approved_by || '—'}{h.remarks ? ` — ${h.remarks}` : ''}</li>
                              ))}
                            </ul>
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                )
              })}
            </div>
          )}
          <p className="text-[11px] text-gray-400">
            Verification requests stay in Approvals until you Approve or Reject — including N/A marks. Nothing auto-expires after 48 hours.
          </p>
        </div>
        )
      })()}

      {/* ── WORK TRACKER (cross-department assignments) ── */}
      {tab === 'tracker' && (
        <WorkTrackerTab
          employeeId={scope?.employee_id}
          depts={depts as any[]}
          showHodInbox={isHodSelfCheck || canManageOrg || (pendingApprovals?.assignment_reviews?.length || 0) > 0}
        />
      )}

      {/* ── EMPLOYEES ── */}
      {tab === 'employees' && (
        <div className="space-y-4">
          <div className="flex items-center justify-between gap-2 flex-wrap">
            <select
              value={selDept}
              onChange={e => setSelDept(e.target.value ? +e.target.value : '')}
              disabled={scopeLevel === 'department'}
              className="border rounded-lg px-3 py-1.5 text-sm disabled:bg-gray-100"
            >
              <option value="">All Departments</option>
              {(depts as any[]).map((d: any) => <option key={d.id} value={d.id}>{d.name}</option>)}
            </select>
            {(canManageOrg || scopeLevel === 'department') && (
            <button onClick={() => setShowEmpForm(true)} className="px-4 py-2 bg-[#002B5B] text-white rounded-lg text-sm font-medium">+ Add Employee</button>
            )}
          </div>
          {showEmpForm && (
            <div className="bg-white rounded-xl border p-4 space-y-3">
              <h3 className="font-semibold text-gray-700">New Employee</h3>
              <div className="grid grid-cols-2 md:grid-cols-3 gap-3">
                <div className="relative"><label className="text-xs text-gray-500">Name *</label>
                  <input value={empForm.name} onChange={e => searchEmpNames(e.target.value)} className="w-full border rounded px-2 py-1.5 text-sm mt-1" autoComplete="off" />
                  {empNameSuggest.length > 0 && (
                    <ul className="absolute z-10 bg-white border rounded shadow-sm mt-0.5 w-full max-h-32 overflow-auto text-xs">
                      {empNameSuggest.map((s: any) => (
                        <li key={s.id} className="px-2 py-1 text-amber-800 border-b last:border-0">⚠ Already exists: {s.name} ({s.emp_code})</li>
                      ))}
                    </ul>
                  )}
                </div>
                <div><label className="text-xs text-gray-500">Employee ID</label>
                  <input value={empForm.emp_code} onChange={e => setEmpForm(f => ({ ...f, emp_code: e.target.value }))} placeholder="Auto if blank" className="w-full border rounded px-2 py-1.5 text-sm mt-1" /></div>
                <div><label className="text-xs text-gray-500">Attendance code</label>
                  <input value={empForm.biometric_code} onChange={e => setEmpForm(f => ({ ...f, biometric_code: e.target.value }))} placeholder="Old machine number" className="w-full border rounded px-2 py-1.5 text-sm mt-1" /></div>
                <div><label className="text-xs text-gray-500">Department</label>
                  <select value={empForm.department_id} onChange={e => setEmpForm(f => ({ ...f, department_id: e.target.value }))} className="w-full border rounded px-2 py-1.5 text-sm mt-1">
                    <option value="">Select</option>
                    {(depts as any[]).map((d: any) => <option key={d.id} value={d.id}>{d.name}</option>)}
                  </select>
                </div>
                {[['designation','Designation'],['phone','Phone'],['email','Email'],['join_date','Join Date']].map(([k,l]) => (
                  <div key={k}><label className="text-xs text-gray-500">{l}</label>
                    <input type={k === 'join_date' ? 'date' : 'text'} value={(empForm as any)[k]} onChange={e => setEmpForm(f => ({ ...f, [k]: e.target.value }))} className="w-full border rounded px-2 py-1.5 text-sm mt-1" /></div>
                ))}
              </div>
              <div className="flex gap-2">
                <button
                  onClick={() => createEmpMut.mutate({
                    name: empForm.name.trim(),
                    emp_code: empForm.emp_code.trim() || undefined,
                    biometric_code: empForm.biometric_code.trim() || undefined,
                    department_id: empForm.department_id ? +empForm.department_id : null,
                    designation: empForm.designation || '',
                    phone: empForm.phone || '',
                    email: empForm.email || '',
                    join_date: empForm.join_date || '',
                    reports_to_employee_id: empForm.reports_to_employee_id ? +empForm.reports_to_employee_id : null,
                  })}
                  disabled={!empForm.name.trim() || createEmpMut.isPending}
                  className="px-4 py-2 bg-[#002B5B] text-white rounded-lg text-sm disabled:opacity-50"
                >
                  {createEmpMut.isPending ? 'Saving…' : 'Save'}
                </button>
                <button onClick={() => setShowEmpForm(false)} className="px-4 py-2 border rounded-lg text-sm">Cancel</button>
              </div>
            </div>
          )}
          <div className="bg-white rounded-xl border overflow-hidden">
            <table className="w-full text-sm">
              <thead className="bg-gray-50 text-xs text-gray-400 uppercase">
                <tr>{['Code','Name','Department','Designation','Email','Phone','Status',''].map(h => <th key={h} className="text-left px-4 py-2">{h}</th>)}</tr>
              </thead>
              <tbody>
                {(employees as any[]).map((e: any) => (
                  <tr key={e.id} className="border-t hover:bg-gray-50">
                    {editEmp?.id === e.id ? (
                      <td colSpan={8} className="px-4 py-3">
                        <div className="grid grid-cols-2 md:grid-cols-4 gap-2">
                          <input value={editEmp.emp_code || ''} onChange={ev => setEditEmp((x: any) => ({ ...x, emp_code: ev.target.value }))} className="border rounded px-2 py-1 text-sm font-mono" placeholder="Emp ID" />
                          <input value={editEmp.biometric_code || ''} onChange={ev => setEditEmp((x: any) => ({ ...x, biometric_code: ev.target.value }))} className="border rounded px-2 py-1 text-sm font-mono" placeholder="Attendance code" />
                          <input value={editEmp.name} onChange={ev => setEditEmp((x: any) => ({ ...x, name: ev.target.value }))} className="border rounded px-2 py-1 text-sm" placeholder="Name" />
                          <select value={editEmp.department_id || ''} onChange={ev => setEditEmp((x: any) => ({ ...x, department_id: +ev.target.value }))} className="border rounded px-2 py-1 text-sm">
                            <option value="">Dept</option>
                            {(depts as any[]).map((d: any) => <option key={d.id} value={d.id}>{d.name}</option>)}
                          </select>
                          <input value={editEmp.designation} onChange={ev => setEditEmp((x: any) => ({ ...x, designation: ev.target.value }))} className="border rounded px-2 py-1 text-sm" placeholder="Designation" />
                          <input value={editEmp.email || ''} onChange={ev => setEditEmp((x: any) => ({ ...x, email: ev.target.value }))} className="border rounded px-2 py-1 text-sm" placeholder="Email" />
                          <div className="flex gap-1 col-span-2">
                            <button onClick={() => updateEmpMut.mutate({ id: e.id, data: { name: editEmp.name, emp_code: editEmp.emp_code, biometric_code: editEmp.biometric_code || '', department_id: editEmp.department_id, designation: editEmp.designation, email: editEmp.email } })} className="px-2 py-1 bg-green-600 text-white rounded text-xs">Save</button>
                            <button onClick={() => setEditEmp(null)} className="px-2 py-1 border rounded text-xs">Cancel</button>
                          </div>
                        </div>
                      </td>
                    ) : (
                      <>
                        <td className="px-4 py-2 font-mono text-xs text-[#002B5B]">{e.emp_code}{e.biometric_code ? <div className="text-[10px] text-gray-400">Att {e.biometric_code}</div> : null}</td>
                        <td className="px-4 py-2 font-semibold">{e.name}</td>
                        <td className="px-4 py-2 text-gray-500">{e.department_name || '—'}</td>
                        <td className="px-4 py-2 text-gray-500">{e.designation || '—'}</td>
                        <td className="px-4 py-2 text-gray-500">{e.email || '—'}</td>
                        <td className="px-4 py-2 text-gray-500">{e.phone || '—'}</td>
                        <td className="px-4 py-2"><span className={`text-xs px-2 py-0.5 rounded-full ${e.status === 'Active' ? 'bg-green-100 text-green-700' : 'bg-gray-100'}`}>{e.status}</span></td>
                        <td className="px-4 py-2">
                          <div className="flex gap-2">
                            <button onClick={() => setEditEmp({ id: e.id, emp_code: e.emp_code, biometric_code: e.biometric_code || '', name: e.name, department_id: e.department_id, designation: e.designation || '', email: e.email || '' })} className="text-xs text-blue-600">✏️</button>
                            {canViewEmployeeList && (
                              <button onClick={() => { if (window.confirm(`Delete employee ${e.name} (${e.emp_code})?`)) deleteEmpMut.mutate(e.id) }} className="text-xs text-red-600">🗑️</button>
                            )}
                            <button onClick={() => { setCheckEmp(e.id); setCheckDate(today()); setTab('check') }} className="text-xs text-teal-700">🔎 Check</button>
                            <button onClick={() => { setAppraisalEmp(e.id); setReportsEmp(e.id); setTab('reports'); setReportsSubTab('appraisal') }} className="text-xs text-purple-600">📁 Appraisal</button>
                          </div>
                        </td>
                      </>
                    )}
                  </tr>
                ))}
              </tbody>
            </table>
            {(employees as any[]).length === 0 && <p className="text-center text-gray-400 py-6 text-sm">No employees.</p>}
          </div>
        </div>
      )}

      {/* ── RESPONSIBILITIES ── */}
      {tab === 'responsibilities' && (
        <div className="space-y-4">
          {!!scope?.employee_id && <AssignViewToggle value={assignView} onChange={setAssignView} />}
          {assignView === 'by_me' && <AssignedByMeTable kind="responsibility" onOpenTracker={() => setTab('tracker')} />}
          <div className="flex items-center justify-between gap-2 flex-wrap">
            <div className="flex gap-2">
              {!isEmployeeScope && (
                <>
                  <select value={selDept} onChange={e => setSelDept(e.target.value ? +e.target.value : '')} className="border rounded-lg px-3 py-1.5 text-sm">
                    <option value="">All Departments</option>
                    {(depts as any[]).map((d: any) => <option key={d.id} value={d.id}>{d.name}</option>)}
                  </select>
                  <select value={selEmp} onChange={e => setSelEmp(e.target.value ? +e.target.value : '')} className="border rounded-lg px-3 py-1.5 text-sm">
                    <option value="">All Employees</option>
                    {pickerEmps.map((e: any) => <option key={e.id} value={e.id}>{e.name}</option>)}
                  </select>
                </>
              )}
            </div>
            <div className="flex gap-2 flex-wrap">
            {canAssignWork && (
            <button onClick={() => setShowRespForm(true)} className="px-4 py-2 bg-[#002B5B] text-white rounded-lg text-sm font-medium">
              + Assign Item
            </button>
            )}
            {canEditAssignments && (
              <>
                <input ref={respImportRef} type="file" accept=".csv,.xlsx,.xls" className="hidden"
                  onChange={e => { const f = e.target.files?.[0]; if (f) importRespMut.mutate(f); e.target.value = '' }} />
                <button type="button" onClick={async () => {
                  try {
                    const res = await api.get('/hrm/import/responsibilities/template', { responseType: 'blob' })
                    const url = URL.createObjectURL(new Blob([res.data], { type: 'text/csv' }))
                    const a = document.createElement('a'); a.href = url; a.download = 'hrm_responsibilities_import_template.csv'; a.click(); URL.revokeObjectURL(url)
                  } catch (e: any) { alert(e?.response?.data?.detail || 'Template download failed') }
                }} title="Schedule columns: Frequency | Schedule Value | Occurrence Day (e.g. Monthly | 3rd | Thursday, Monthly | Fixed Date | 25, Fortnightly | 2nd | Monday) + Linked Person"
                  className="text-xs px-2 py-1.5 border rounded-lg text-gray-600 hover:bg-gray-50">📥 Template</button>
                {canManageOrg && (
                  <button type="button" onClick={() => setShowHolidays(true)} className="text-xs px-2 py-1.5 border rounded-lg text-gray-600 hover:bg-gray-50">📅 Holidays</button>
                )}
                <button onClick={() => respImportRef.current?.click()} disabled={importRespMut.isPending}
                  className="px-4 py-2 border border-[#002B5B] text-[#002B5B] rounded-lg text-sm font-medium disabled:opacity-50">
                  {importRespMut.isPending ? 'Importing…' : '📥 Import Sheet'}
                </button>
              </>
            )}
            </div>
          </div>
          {showRespForm && (
            <div className="bg-white rounded-xl border p-4 space-y-3">
              <h3 className="font-semibold text-gray-700">Assign Responsibility</h3>
              <p className="text-[11px] text-gray-500">{t(lang, 'scheduleNote')}</p>
              <div className="grid grid-cols-2 md:grid-cols-3 gap-3">
                <div><label className="text-xs text-gray-500">Employee *</label>
                  <select value={respForm.employee_id} onChange={e => setRespForm(f => ({ ...f, employee_id: e.target.value }))} className="w-full border rounded px-2 py-1.5 text-sm mt-1">
                    <option value="">Select</option>
                    {teamEmps.map((e: any) => <option key={e.id} value={e.id}>{e.name} ({e.department_name || '—'})</option>)}
                  </select>
                </div>
                <div className="col-span-2"><label className="text-xs text-gray-500">Title *</label>
                  <input value={respForm.title} onChange={e => setRespForm(f => ({ ...f, title: e.target.value }))} className="w-full border rounded px-2 py-1.5 text-sm mt-1" /></div>
                <div className="col-span-2"><label className="text-xs text-gray-500">Description</label>
                  <input value={respForm.description} onChange={e => setRespForm(f => ({ ...f, description: e.target.value }))} className="w-full border rounded px-2 py-1.5 text-sm mt-1" /></div>
                <div><label className="text-xs text-gray-500">{t(lang, 'frequency')}</label>
                  <select value={respForm.frequency} onChange={e => setRespForm(f => ({ ...f, frequency: e.target.value }))} className="w-full border rounded px-2 py-1.5 text-sm mt-1">
                    {FREQUENCIES.map(f => <option key={f}>{f}</option>)}
                  </select>
                </div>
                {respForm.frequency === 'Twice a Week' && (
                  <WeekdayPairInput value={respForm.schedule_weekday} onChange={v => setRespForm(f => ({ ...f, schedule_weekday: v }))} />
                )}
                {(respForm.frequency === 'Weekly' || respForm.frequency === 'Fortnightly') && (
                  <div><label className="text-xs text-gray-500">{t(lang, 'weekday')} *</label>
                    <select value={respForm.schedule_weekday} onChange={e => setRespForm(f => ({ ...f, schedule_weekday: e.target.value }))} className="w-full border rounded px-2 py-1.5 text-sm mt-1">
                      <option value="">Select</option>
                      {WEEKDAYS.map(d => <option key={d}>{d}</option>)}
                    </select>
                  </div>
                )}
                {respForm.frequency === 'Monthly' && (
                  <div><label className="text-xs text-gray-500">{t(lang, 'monthDay')} *</label>
                    <input type="number" min={1} max={31} value={respForm.schedule_month_day || ''} onChange={e => setRespForm(f => ({ ...f, schedule_month_day: +e.target.value }))} className="w-full border rounded px-2 py-1.5 text-sm mt-1" />
                  </div>
                )}
                {SCHEDULE_RULE_FREQS.includes(respForm.frequency) && (
                  <ScheduleRuleInput value={respForm.schedule_rule} onChange={v => setRespForm(f => ({ ...f, schedule_rule: v }))} />
                )}
                {respForm.frequency === 'Quarterly' && (
                  <div><label className="text-xs text-gray-500">Anchor month *</label>
                    <select value={respForm.schedule_month || ''} onChange={e => setRespForm(f => ({ ...f, schedule_month: +e.target.value }))} className="w-full border rounded px-2 py-1.5 text-sm mt-1">
                      <option value="">Select month</option>
                      {MONTHS.map(m => <option key={m.value} value={m.value}>{m.label}</option>)}
                    </select>
                    <p className="text-[10px] text-gray-400 mt-0.5">Repeats every 3 months from the selected month</p>
                  </div>
                )}
                <div><label className="text-xs text-gray-500">Linked Person (supervisor / approver)</label>
                  <select value={respForm.linked_to_employee_id} onChange={e => setRespForm(f => ({ ...f, linked_to_employee_id: e.target.value }))} className="w-full border rounded px-2 py-1.5 text-sm mt-1">
                    <option value="">{scope?.employee_id ? 'Me (assigner) approves completion' : 'Select accountable person'}</option>
                    {assignPickers.map((e: any) => <option key={e.id} value={e.id}>{e.name} ({e.department_name || '—'})</option>)}
                  </select>
                  <p className="text-[10px] text-gray-400 mt-0.5">Anyone in the organization. Shown on Employee Check so the employee knows who supervises or approves this task.</p>
                </div>
                <div><label className="text-xs text-gray-500">Backup person{respForm.mandatory ? ' *' : ''}</label>
                  <select value={respForm.backup_employee_id} onChange={e => setRespForm(f => ({ ...f, backup_employee_id: e.target.value }))} className="w-full border rounded px-2 py-1.5 text-sm mt-1">
                    <option value="">Select backup…</option>
                    {assignPickers.filter((e: any) => String(e.id) !== String(respForm.employee_id)).map((e: any) => <option key={e.id} value={e.id}>{e.name} ({e.department_name || '—'})</option>)}
                  </select>
                  <p className="text-[10px] text-gray-400 mt-0.5">Anyone active in the organization (all departments).</p>
                </div>
                <div><label className="text-xs text-gray-500">Category</label>
                  <select value={respForm.category} onChange={e => setRespForm(f => ({ ...f, category: e.target.value }))} className="w-full border rounded px-2 py-1.5 text-sm mt-1">
                    {CATEGORIES.map(c => <option key={c}>{c}</option>)}
                  </select>
                </div>
                <div><label className="text-xs text-gray-500">{t(lang, 'priority')}</label>
                  <select value={respForm.priority} onChange={e => setRespForm(f => ({ ...f, priority: e.target.value }))} className="w-full border rounded px-2 py-1.5 text-sm mt-1">
                    {PRIORITIES.map(pr => <option key={pr}>{pr}</option>)}
                  </select>
                </div>
                <div><label className="text-xs text-gray-500">Expected Time <span className="text-gray-400">(optional)</span></label>
                  <input value={respForm.expected_time} onChange={e => setRespForm(f => ({ ...f, expected_time: e.target.value }))}
                    placeholder="e.g. 30, 1:00, or 30m" className="w-full border rounded px-2 py-1.5 text-sm mt-1" />
                </div>
                <div><label className="text-xs text-gray-500">KPI Weightage % <span className="text-gray-400">(optional)</span></label>
                  <input type="number" min={0} max={100} step="0.1" value={respForm.kpi_weightage}
                    onChange={e => setRespForm(f => ({ ...f, kpi_weightage: e.target.value }))}
                    placeholder="0–100" className="w-full border rounded px-2 py-1.5 text-sm mt-1" />
                </div>
                <div><label className="text-xs text-gray-500">{t(lang, 'mandatory')}</label>
                  <select value={respForm.mandatory ? 'yes' : 'no'} onChange={e => setRespForm(f => ({ ...f, mandatory: e.target.value === 'yes' }))} className="w-full border rounded px-2 py-1.5 text-sm mt-1">
                    <option value="no">{t(lang, 'no')}</option>
                    <option value="yes">{t(lang, 'yes')}</option>
                  </select>
                </div>
                <div><label className="text-xs text-gray-500">{t(lang, 'assignedBy')}</label>
                  <select value={respForm.added_by} onChange={e => setAssignedBy('resp', e.target.value)} className="w-full border rounded px-2 py-1.5 text-sm mt-1">
                    <option value="">Select</option>
                    {assigneeOptions.map(o => <option key={o.name} value={o.name}>{o.name}</option>)}
                  </select>
                </div>
                <AssignExtraFields value={assignExtra} onChange={setAssignExtra} />
              </div>
              <div className="flex gap-2">
                <button type="button" onClick={() => submitAssign({ ...respForm, mode: 'responsibility' as const, department_id: '', due_date: '' })} disabled={!respForm.employee_id || !respForm.title || (respForm.mandatory && !respForm.backup_employee_id) || createRespMut.isPending} className="px-4 py-2 bg-[#002B5B] text-white rounded-lg text-sm disabled:opacity-50">{createRespMut.isPending ? 'Saving…' : 'Assign'}</button>
                <button onClick={() => setShowRespForm(false)} className="px-4 py-2 border rounded-lg text-sm">Cancel</button>
              </div>
            </div>
          )}
          {assignView === 'to_me' && (() => {
            const grouped: Record<string, any[]> = {}
            ;filteredResponsibilities.forEach((r: any) => { const key = r.employee_name || 'Unknown'; if (!grouped[key]) grouped[key] = []; grouped[key].push(r) })
            return (
              <>
                <div className="bg-white rounded-xl border p-3 flex flex-wrap gap-2 text-xs">
                  <span className="font-semibold text-gray-500 self-center">{t(lang, 'filters')}:</span>
                  <input placeholder="Title" value={respTitleFilter} onChange={e => setRespTitleFilter(e.target.value)} className="border rounded px-2 py-1" />
                  <select value={respFreqFilter} onChange={e => setRespFreqFilter(e.target.value)} className="border rounded px-2 py-1">
                    <option value="">Frequency</option>
                    {FREQUENCIES.map(f => <option key={f}>{f}</option>)}
                  </select>
                  <select value={respPriorityFilter} onChange={e => setRespPriorityFilter(e.target.value)} className="border rounded px-2 py-1">
                    <option value="">Priority</option>
                    {PRIORITIES.map(p => <option key={p}>{p}</option>)}
                  </select>
                  <input placeholder="Assigned By" value={respAssignedByFilter} onChange={e => setRespAssignedByFilter(e.target.value)} className="border rounded px-2 py-1" />
                </div>
            {Object.entries(grouped).map(([empName, resps]) => (
              <div key={empName} className="bg-white rounded-xl border overflow-hidden">
                <div className="px-4 py-2 bg-[#002B5B] text-white text-sm font-semibold flex justify-between">
                  <span>👤 {empName}</span>
                  <span className="text-blue-200 text-xs">{resps[0]?.department_name || ''} · {resps.length} tasks</span>
                </div>
                <div className="hrm-sticky-scroll">
                <table className="w-full text-sm min-w-[900px]">
                  <thead className="text-gray-400 text-xs uppercase bg-gray-50">
                    <tr><th className="text-left px-4 py-2">Task</th><th className="text-left px-4 py-2">Description</th><th className="text-left px-4 py-2">Frequency</th><th className="text-left px-4 py-2">Linked Person</th><th className="text-left px-4 py-2">Backup</th><th className="text-left px-4 py-2">Priority</th><th className="text-left px-4 py-2">Added By</th><th className="px-4 py-2"></th></tr>
                  </thead>
                  <tbody>
                    {resps.map((r: any) => (
                      <tr key={r.id} className="border-t hover:bg-gray-50">
                        {editResp?.id === r.id ? (
                          <td colSpan={8} className="px-4 py-3">
                            <div className="grid grid-cols-2 md:grid-cols-4 gap-2">
                              <input value={editResp.title} onChange={e => setEditResp((x: any) => ({ ...x, title: e.target.value }))} className="border rounded px-2 py-1 text-sm col-span-2" placeholder="Title" />
                              <input value={editResp.description || ''} onChange={e => setEditResp((x: any) => ({ ...x, description: e.target.value }))} className="border rounded px-2 py-1 text-sm col-span-2" placeholder="Description" />
                              <div>
                                <label className="text-[10px] text-gray-400">Frequency</label>
                                <select value={editResp.frequency} onChange={e => setEditResp((x: any) => ({ ...x, frequency: e.target.value }))} className="w-full border rounded px-2 py-1 text-sm">
                                  {FREQUENCIES.map(f => <option key={f}>{f}</option>)}
                                </select>
                              </div>
                              {editResp.frequency === 'Twice a Week' && (
                                <WeekdayPairInput compact value={editResp.schedule_weekday || ''} onChange={v => setEditResp((x: any) => ({ ...x, schedule_weekday: v }))} />
                              )}
                              {(editResp.frequency === 'Weekly' || editResp.frequency === 'Fortnightly') && (
                                <div>
                                  <label className="text-[10px] text-gray-400">Weekday *</label>
                                  <select value={editResp.schedule_weekday || ''} onChange={e => setEditResp((x: any) => ({ ...x, schedule_weekday: e.target.value }))} className="w-full border rounded px-2 py-1 text-sm">
                                    <option value="">Select</option>
                                    {WEEKDAYS.map(d => <option key={d}>{d}</option>)}
                                  </select>
                                </div>
                              )}
                              {editResp.frequency === 'Monthly' && (
                                <div>
                                  <label className="text-[10px] text-gray-400">Day of month *</label>
                                  <input type="number" min={1} max={31} value={editResp.schedule_month_day || ''} onChange={e => setEditResp((x: any) => ({ ...x, schedule_month_day: +e.target.value }))} className="w-full border rounded px-2 py-1 text-sm" />
                                </div>
                              )}
                              {SCHEDULE_RULE_FREQS.includes(editResp.frequency) && (
                                <ScheduleRuleInput compact value={editResp.schedule_rule || ''} onChange={v => setEditResp((x: any) => ({ ...x, schedule_rule: v }))} />
                              )}
                              {editResp.frequency === 'Quarterly' && (
                                <div>
                                  <label className="text-[10px] text-gray-400">Anchor month *</label>
                                  <select value={editResp.schedule_month || ''} onChange={e => setEditResp((x: any) => ({ ...x, schedule_month: +e.target.value }))} className="w-full border rounded px-2 py-1 text-sm">
                                    <option value="">Select</option>
                                    {MONTHS.map(m => <option key={m.value} value={m.value}>{m.label}</option>)}
                                  </select>
                                </div>
                              )}
                              <div>
                                <label className="text-[10px] text-gray-400">Category</label>
                                <select value={editResp.category} onChange={e => setEditResp((x: any) => ({ ...x, category: e.target.value }))} className="w-full border rounded px-2 py-1 text-sm">
                                  {CATEGORIES.map(c => <option key={c}>{c}</option>)}
                                </select>
                              </div>
                              <div>
                                <label className="text-[10px] text-gray-400">Priority</label>
                                <select value={editResp.priority || 'Medium'} onChange={e => setEditResp((x: any) => ({ ...x, priority: e.target.value }))} className="w-full border rounded px-2 py-1 text-sm">
                                  {PRIORITIES.map(pr => <option key={pr}>{pr}</option>)}
                                </select>
                              </div>
                              <div>
                                <label className="text-[10px] text-gray-400">Mandatory</label>
                                <select value={editResp.mandatory ? 'yes' : 'no'} onChange={e => setEditResp((x: any) => ({ ...x, mandatory: e.target.value === 'yes' }))} className="w-full border rounded px-2 py-1 text-sm">
                                  <option value="no">No</option>
                                  <option value="yes">Yes</option>
                                </select>
                              </div>
                              <div>
                                <label className="text-[10px] text-gray-400">Expected Time</label>
                                <input value={editResp.expected_time || ''} onChange={e => setEditResp((x: any) => ({ ...x, expected_time: e.target.value }))} placeholder="30 or 1:00" className="w-full border rounded px-2 py-1 text-sm" />
                                <label className="text-[10px] text-gray-400 mt-1 block">KPI Weightage %</label>
                                <input type="number" min={0} max={100} step="0.1" value={editResp.kpi_weightage ?? ''} onChange={e => setEditResp((x: any) => ({ ...x, kpi_weightage: e.target.value }))} className="w-full border rounded px-2 py-1 text-sm" />
                              </div>
                              <div className="col-span-2">
                                <label className="text-[10px] text-gray-400">Assigned To</label>
                                <select value={editResp.employee_id} onChange={e => setEditResp((x: any) => ({ ...x, employee_id: +e.target.value }))} className="w-full border rounded px-2 py-1 text-sm">
                                  {(canEditAssignments ? pickerEmps : allEmps as any[]).map((e: any) => <option key={e.id} value={e.id}>{e.name}</option>)}
                                </select>
                              </div>
                              <div className="col-span-2">
                                <label className="text-[10px] text-gray-400">Accountable person *</label>
                                <select value={editResp.linked_to_employee_id || ''} onChange={e => setEditResp((x: any) => ({ ...x, linked_to_employee_id: e.target.value ? +e.target.value : '' }))} className="w-full border rounded px-2 py-1 text-sm">
                                  <option value="">Select accountable person</option>
                                  {(canEditAssignments ? assignPickers : allEmps as any[]).map((e: any) => <option key={e.id} value={e.id}>{e.name}</option>)}
                                </select>
                              </div>
                              <div>
                                <label className="text-[10px] text-gray-400">Backup person{editResp.mandatory ? ' *' : ''}</label>
                                <select value={editResp.backup_employee_id || ''} onChange={e => setEditResp((x: any) => ({ ...x, backup_employee_id: e.target.value ? +e.target.value : '' }))} className="w-full border rounded px-2 py-1 text-sm">
                                  <option value="">Select…</option>
                                  {(canEditAssignments ? assignPickers : allEmps as any[]).filter((e: any) => e.id !== editResp.employee_id).map((e: any) => <option key={e.id} value={e.id}>{e.name}</option>)}
                                </select>
                              </div>
                              <div className="flex gap-2 col-span-2">
                                <button onClick={() => {
                                  const editRule = SCHEDULE_RULE_FREQS.includes(editResp.frequency) ? String(editResp.schedule_rule || '').trim() : ''
                                  if ((editResp.frequency === 'Weekly' || (editResp.frequency === 'Fortnightly' && !editRule)) && !editResp.schedule_weekday) { alert('Select a weekday for Weekly/Fortnightly (or set a Dynamic Schedule Rule for Fortnightly)'); return }
                                  if (editResp.frequency === 'Twice a Week' && !weekdayPairValid(editResp.schedule_weekday)) { alert('Select two different weekdays for Twice a Week'); return }
                                  if (editResp.frequency === 'Monthly' && !editRule && !(editResp.schedule_month_day > 0)) { alert('Select calendar day or a Dynamic Schedule Rule for Monthly'); return }
                                  if (editResp.frequency === 'Quarterly' && !(editResp.schedule_month > 0)) { alert('Select anchor month for Quarterly'); return }
                                  if (!editResp.linked_to_employee_id) { alert('Accountable person is required'); return }
                                  if (editResp.mandatory && !editResp.backup_employee_id) { alert('Backup person is required for mandatory responsibilities'); return }
                                  if (editResp.backup_employee_id && +editResp.backup_employee_id === +editResp.employee_id) { alert('Backup must differ from assignee'); return }
                                  updateRespMut.mutate({ id: r.id, data: { title: editResp.title, description: editResp.description, frequency: editResp.frequency, category: editResp.category, employee_id: editResp.employee_id, linked_to_employee_id: editResp.linked_to_employee_id || null, priority: editResp.priority || 'Medium', mandatory: !!editResp.mandatory, schedule_weekday: editResp.schedule_weekday || '', schedule_month_day: editResp.schedule_month_day || 0, schedule_month: editResp.schedule_month || 0, schedule_rule: editRule, expected_time: editResp.expected_time || '', kpi_weightage: editResp.kpi_weightage === '' || editResp.kpi_weightage == null ? 0 : +editResp.kpi_weightage, backup_employee_id: editResp.backup_employee_id || null } })
                                }} disabled={!editResp.title || updateRespMut.isPending} className="px-3 py-1 bg-green-600 text-white rounded text-xs">Save</button>
                                <button onClick={() => setEditResp(null)} className="px-3 py-1 border rounded text-xs">Cancel</button>
                              </div>
                            </div>
                          </td>
                        ) : (
                          <>
                            <td className="px-4 py-2 font-medium">{r.title}{r.mandatory ? <span className="ml-1 text-[10px] text-red-600">*</span> : null}</td>
                            <td className="px-4 py-2 text-xs text-gray-500">{r.description || '—'}</td>
                            <td className="px-4 py-2"><span className={`text-xs px-2 py-0.5 rounded-full font-medium ${r.frequency === 'Daily' ? 'bg-blue-100 text-blue-700' : r.frequency === 'Weekly' ? 'bg-purple-100 text-purple-700' : 'bg-green-100 text-green-700'}`}>{r.frequency}{r.schedule_rule ? ` · ${r.schedule_rule}` : `${r.schedule_weekday ? ` · ${r.schedule_weekday}` : ''}${r.schedule_month_day ? ` · D${r.schedule_month_day}` : ''}`}</span></td>
                            <td className="px-4 py-2 text-xs text-indigo-800">{r.linked_to_employee_name || 'Self-complete'}</td>
                            <td className="px-4 py-2 text-xs text-violet-800">
                              {r.backup_employee_name || '—'}
                            </td>
                            <td className="px-4 py-2 text-xs"><span className={`px-1.5 py-0.5 rounded ${priorityStyle(r.priority || 'Medium')}`}>{r.priority || 'Medium'}</span></td>
                            <td className="px-4 py-2 text-xs text-gray-400">{r.added_by || '—'}</td>
                            <td className="px-4 py-2">
                              {(canMutateRecords || (isEmployeeScope && Number(scope?.employee_id) === Number(r.employee_id))) && (
                                <div className="flex gap-2 flex-wrap">
                                  {!!r.mandatory && (
                                    <button
                                      type="button"
                                      onClick={() => openReassignModal({ id: r.id, title: r.title, employee_id: r.employee_id })}
                                      className="text-xs text-amber-800 border border-amber-700 px-1.5 py-0.5 rounded"
                                    >
                                      Reassign
                                    </button>
                                  )}
                                  {canMutateRecords && !(isHodSelfCheck && Number(r.employee_id) === Number(scope?.employee_id)) && (
                                    <>
                                      <button onClick={() => setEditResp({ id: r.id, title: r.title, description: r.description || '', frequency: r.frequency, category: r.category, employee_id: r.employee_id, linked_to_employee_id: r.linked_to_employee_id || '', priority: r.priority || 'Medium', mandatory: !!r.mandatory, schedule_weekday: r.schedule_weekday || '', schedule_month_day: r.schedule_month_day || 0, schedule_month: r.schedule_month || 0, schedule_rule: r.schedule_rule || '', expected_time: r.expected_time || '', kpi_weightage: r.kpi_weightage ?? '', backup_employee_id: r.backup_employee_id || '', backup_allocation_value: r.backup_allocation_value || 1, backup_allocation_unit: r.backup_allocation_unit || 'days' })} className="text-xs text-blue-600">✏️</button>
                                      {canDeleteHrm && (
                                        <button onClick={() => { if (window.confirm('Remove?')) deleteRespMut.mutate(r.id) }} className="text-xs text-red-500">🗑️</button>
                                      )}
                                    </>
                                  )}
                                </div>
                              )}
                            </td>
                          </>
                        )}
                      </tr>
                    ))}
                  </tbody>
                </table>
                </div>
              </div>
            ))}
              </>
            )
          })()}
        </div>
      )}

      {/* ── ONE-TIME TASKS ── */}
      {tab === 'tasks' && (
        <div className="space-y-4">
          {!!scope?.employee_id && <AssignViewToggle value={assignView} onChange={setAssignView} />}
          {assignView === 'by_me' && <AssignedByMeTable kind="task" onOpenTracker={() => setTab('tracker')} />}
          <div className="bg-blue-50 border border-blue-100 rounded-xl px-4 py-3 text-sm text-blue-900">
            <b>Tasks</b> are one-time assignments with HOD approval. Start, pause and complete them in <b>Employee Check</b> (time slots).
            Recurring daily/weekly work stays under <b>Responsibilities</b> and the HOD view.
          </div>
          <div className="flex items-center justify-between gap-2 flex-wrap">
            <div className="flex gap-2 flex-wrap">
              {!isEmployeeScope && (
                <select value={selDept} onChange={e => setSelDept(e.target.value ? +e.target.value : '')} className="border rounded-lg px-3 py-1.5 text-sm">
                  <option value="">All Departments</option>
                  {(depts as any[]).map((d: any) => <option key={d.id} value={d.id}>{d.name}</option>)}
                </select>
              )}
              {!isEmployeeScope && (
                <select value={selEmp} onChange={e => setSelEmp(e.target.value ? +e.target.value : '')} className="border rounded-lg px-3 py-1.5 text-sm">
                  <option value="">All Employees</option>
                  {(allEmps as any[]).map((e: any) => <option key={e.id} value={e.id}>{e.name}</option>)}
                </select>
              )}
              <select value={taskStatusFilter} onChange={e => setTaskStatusFilter(e.target.value)} className="border rounded-lg px-3 py-1.5 text-sm">
                <option value="">All Statuses</option>
                {ONE_TIME_STATUSES.map(s => <option key={s} value={s}>{s}</option>)}
              </select>
            </div>
            {canCreateTask && (
              <div className="flex gap-2 flex-wrap">
                <button onClick={() => {
                  if (canSelfAssignTask && scope?.employee_id) {
                    setTaskForm(f => ({ ...f, employee_id: scope.employee_id, assigned_by: 'Self' }))
                  }
                  setShowTaskForm(true)
                }} className="px-4 py-2 bg-[#002B5B] text-white rounded-lg text-sm font-medium">
                  {canSelfAssignTask ? '+ Add My Task' : '+ Assign Item'}
                </button>
                {canAssignTasks && (
                  <>
                <input ref={taskImportRef} type="file" accept=".csv,.xlsx,.xls" className="hidden"
                  onChange={e => { const f = e.target.files?.[0]; if (f) importTaskMut.mutate(f); e.target.value = '' }} />
                <button type="button" onClick={async () => {
                  try {
                    const res = await api.get('/hrm/import/one-time-tasks/template', { responseType: 'blob' })
                    const url = URL.createObjectURL(new Blob([res.data], { type: 'text/csv' }))
                    const a = document.createElement('a'); a.href = url; a.download = 'hrm_tasks_import_template.csv'; a.click(); URL.revokeObjectURL(url)
                  } catch (e: any) { alert(e?.response?.data?.detail || 'Template download failed') }
                }} className="text-xs px-2 py-1.5 border rounded-lg text-gray-600 hover:bg-gray-50">📥 Template</button>
                <button onClick={() => taskImportRef.current?.click()} disabled={importTaskMut.isPending}
                  className="px-4 py-2 border border-[#002B5B] text-[#002B5B] rounded-lg text-sm font-medium disabled:opacity-50">
                  {importTaskMut.isPending ? 'Importing…' : '📥 Import Sheet'}
                </button>
                  </>
                )}
              </div>
            )}
          </div>

          {showTaskForm && canCreateTask && (
            <div className="bg-white rounded-xl border p-4 space-y-3">
              <h3 className="font-semibold text-gray-700">{canSelfAssignTask ? 'My Task (self-assign)' : 'Assign Task'}</h3>
              <div className="grid grid-cols-2 md:grid-cols-3 gap-3">
                <div><label className="text-xs text-gray-500">Employee *</label>
                  {canSelfAssignTask ? (
                    <input readOnly value={pickerEmps.find((e: any) => e.id === scope?.employee_id)?.name || 'Me'}
                      className="w-full border rounded px-2 py-1.5 text-sm mt-1 bg-gray-50" />
                  ) : (
                  <select value={taskForm.employee_id} onChange={e => setTaskForm(f => ({ ...f, employee_id: e.target.value }))} className="w-full border rounded px-2 py-1.5 text-sm mt-1">
                    <option value="">Select</option>
                    {teamEmps.map((e: any) => <option key={e.id} value={e.id}>{e.name} ({e.department_name || '—'})</option>)}
                  </select>
                  )}
                </div>
                <div className="col-span-2"><label className="text-xs text-gray-500">Title *</label>
                  <input value={taskForm.title} onChange={e => setTaskForm(f => ({ ...f, title: e.target.value }))} className="w-full border rounded px-2 py-1.5 text-sm mt-1" /></div>
                <div className="col-span-2"><label className="text-xs text-gray-500">Description</label>
                  <input value={taskForm.description} onChange={e => setTaskForm(f => ({ ...f, description: e.target.value }))} className="w-full border rounded px-2 py-1.5 text-sm mt-1" /></div>
                <div><label className="text-xs text-gray-500">{t(lang, 'dueDate')}</label>
                  <input type="date" value={taskForm.due_date} onChange={e => setTaskForm(f => ({ ...f, due_date: e.target.value }))} className="w-full border rounded px-2 py-1.5 text-sm mt-1" /></div>
                <div><label className="text-xs text-gray-500">{t(lang, 'priority')}</label>
                  <select value={taskForm.priority} onChange={e => setTaskForm(f => ({ ...f, priority: e.target.value }))} className="w-full border rounded px-2 py-1.5 text-sm mt-1">
                    {PRIORITIES.map(pr => <option key={pr}>{pr}</option>)}
                  </select>
                </div>
                <div><label className="text-xs text-gray-500">{t(lang, 'assignedBy')}</label>
                  <select value={taskForm.assigned_by} onChange={e => setAssignedBy('task', e.target.value)} className="w-full border rounded px-2 py-1.5 text-sm mt-1">
                    <option value="">Select</option>
                    {assigneeOptions.map(o => <option key={o.name} value={o.name}>{o.name}</option>)}
                  </select>
                </div>
                <div><label className="text-xs text-gray-500">Linked Person (optional)</label>
                  <select value={taskForm.linked_to_employee_id || ''} onChange={e => setTaskForm(f => ({ ...f, linked_to_employee_id: e.target.value }))} className="w-full border rounded px-2 py-1.5 text-sm mt-1">
                    <option value="">—</option>
                    {assignPickers.filter((e: any) => String(e.id) !== String(taskForm.employee_id)).map((e: any) => (
                      <option key={e.id} value={e.id}>{e.name} ({e.department_name || '—'})</option>
                    ))}
                  </select>
                </div>
                <AssignExtraFields value={assignExtra} onChange={setAssignExtra} />
              </div>
              <div className="flex gap-2">
                <button
                  type="button"
                  onClick={() => submitAssign({
                    mode: 'task',
                    employee_id: taskForm.employee_id,
                    department_id: '',
                    title: taskForm.title,
                    description: taskForm.description,
                    frequency: 'Daily',
                    category: 'General',
                    added_by: taskForm.assigned_by,
                    assigned_by_employee_id: taskForm.assigned_by_employee_id || '',
                    due_date: taskForm.due_date,
                    priority: taskForm.priority,
                    mandatory: false,
                    schedule_weekday: '',
                    schedule_month_day: 0,
                    schedule_month: 0,
                    schedule_rule: '',
                    expected_time: '',
                    kpi_weightage: 0,
                    linked_to_employee_id: taskForm.linked_to_employee_id || '',
                    backup_employee_id: '',
                    backup_allocation_value: 0,
                    backup_allocation_unit: 'days',
                  })}
                  disabled={!taskForm.employee_id || !taskForm.title || createOneTimeTaskMut.isPending}
                  className="px-4 py-2 bg-[#002B5B] text-white rounded-lg text-sm disabled:opacity-50">
                  {createOneTimeTaskMut.isPending ? 'Saving…' : 'Assign'}
                </button>
                <button type="button" onClick={() => setShowTaskForm(false)} className="px-4 py-2 border rounded-lg text-sm">Cancel</button>
              </div>
            </div>
          )}

          {assignView === 'to_me' && (
          <div className="bg-white rounded-xl border overflow-hidden">
            <div className="px-3 py-2 flex flex-wrap gap-2 text-xs border-b">
              <input placeholder="Title" value={taskTitleFilter} onChange={e => setTaskTitleFilter(e.target.value)} className="border rounded px-2 py-1" />
              <select value={taskPriorityFilter} onChange={e => setTaskPriorityFilter(e.target.value)} className="border rounded px-2 py-1">
                <option value="">Priority</option>
                {PRIORITIES.map(p => <option key={p}>{p}</option>)}
              </select>
              <input placeholder="Assigned By" value={taskAssignedByFilter} onChange={e => setTaskAssignedByFilter(e.target.value)} className="border rounded px-2 py-1" />
            </div>
            <div className="hrm-sticky-scroll">
            <table className="w-full text-sm min-w-[900px]">
              <thead className="text-gray-400 text-xs uppercase bg-gray-50">
                <tr>
                  <th className="text-left px-4 py-2">Task</th>
                  <th className="text-left px-4 py-2">Employee</th>
                  <th className="text-left px-4 py-2">Assigned By</th>
                  <th className="text-left px-4 py-2">Priority</th>
                  <th className="text-left px-4 py-2">Due</th>
                  <th className="text-left px-4 py-2">Status</th>
                  <th className="text-left px-4 py-2">Time</th>
                  <th className="px-4 py-2 text-right">Actions</th>
                </tr>
              </thead>
              <tbody>
                {filteredTasks.map((t: any) => (
                  <tr key={t.id} className="border-t hover:bg-gray-50 align-top">
                    {editTask?.id === t.id ? (
                      <td colSpan={8} className="px-4 py-3">
                        <div className="grid grid-cols-2 md:grid-cols-3 gap-2">
                          <input value={editTask.title} onChange={e => setEditTask((x: any) => ({ ...x, title: e.target.value }))} className="border rounded px-2 py-1 text-sm col-span-2" placeholder="Task title" />
                          <input value={editTask.description || ''} onChange={e => setEditTask((x: any) => ({ ...x, description: e.target.value }))} className="border rounded px-2 py-1 text-sm col-span-2" placeholder="Description" />
                          <input type="date" value={editTask.due_date || ''} onChange={e => setEditTask((x: any) => ({ ...x, due_date: e.target.value }))} className="border rounded px-2 py-1 text-sm" />
                          <select value={editTask.employee_id} onChange={e => setEditTask((x: any) => ({ ...x, employee_id: +e.target.value }))} className="border rounded px-2 py-1 text-sm col-span-2">
                            {(allEmps as any[]).map((e: any) => <option key={e.id} value={e.id}>{e.name}</option>)}
                          </select>
                          <div className="flex gap-2 col-span-3">
                            <button onClick={() => updateOneTimeTaskMut.mutate({ id: t.id, data: { title: editTask.title, description: editTask.description, due_date: editTask.due_date, employee_id: editTask.employee_id } })} disabled={!editTask.title || updateOneTimeTaskMut.isPending} className="px-3 py-1 bg-green-600 text-white rounded text-xs">Save</button>
                            <button onClick={() => setEditTask(null)} className="px-3 py-1 border rounded text-xs">Cancel</button>
                          </div>
                        </div>
                      </td>
                    ) : (
                      <>
                        <td className="px-4 py-3">
                          <p className="font-medium text-gray-800">{t.title}</p>
                          {t.description && <p className="text-xs text-gray-400 mt-0.5">{t.description}</p>}
                          <BackupPersonLine item={t} />
                        </td>
                        <td className="px-4 py-3">
                          <p className="font-medium">{t.employee_name}</p>
                          <p className="text-xs text-gray-400">{t.department_name || '—'}</p>
                        </td>
                        <td className="px-4 py-3 text-xs text-gray-600">{t.assigned_by || '—'}</td>
                        <td className="px-4 py-3"><span className={`text-xs px-1.5 py-0.5 rounded ${priorityStyle(t.priority || 'Medium')}`}>{t.priority || 'Medium'}</span></td>
                        <td className="px-4 py-3 text-gray-600">{t.due_date || '—'}</td>
                        <td className="px-4 py-3">
                          <span className={`text-xs px-2 py-0.5 rounded-full font-medium ${oneTimeStatusStyle(t.status)}`}>
                            {t.status === 'In Progress' && t.paused_at
                              ? (Number(t.auto_paused) ? 'Auto-paused' : 'Paused')
                              : t.status}
                          </span>
                          {t.status === 'On Hold' && (
                            <p className="text-[10px] text-orange-700 mt-0.5">Resumes {t.hold_until}{t.hold_reason ? ` · ${t.hold_reason}` : ''}</p>
                          )}
                          {Number(t.auto_approved) > 0 && (
                            <p className="text-[10px] mt-0.5 inline-block px-1 rounded bg-purple-100 text-purple-800">Auto-approved</p>
                          )}
                          {t.achievement_pct != null && t.achievement_pct !== '' && (
                            <p className="text-[10px] mt-0.5 text-indigo-700">Achieved {t.achievement_pct}%</p>
                          )}
                        </td>
                        <td className="px-4 py-3 text-xs text-gray-500">
                          <p>Start: {fmtDateTime(t.started_at)}</p>
                          {t.paused_at && <p className="text-amber-700">Paused: {fmtDateTime(t.paused_at)}{Number(t.auto_paused) ? ' (auto)' : ''}</p>}
                          <p>End: {fmtDateTime(t.completed_at)}</p>
                          <p className="font-semibold text-[#002B5B] mt-0.5">
                            {t.time_slots?.length ? t.total_work_label : fmtDuration(t.duration_minutes)}
                            {t.time_slots?.length ? <span className="font-normal text-gray-400"> · {t.time_slots.length} slot{t.time_slots.length === 1 ? '' : 's'}</span> : null}
                            {t.has_manual_slots && <span className="ml-1 text-yellow-700">✎</span>}
                          </p>
                          {manualTimeOpen === t.id ? (
                            <div className="flex gap-1 mt-1">
                              <input value={manualTimeVal} onChange={e => setManualTimeVal(e.target.value)} placeholder="HH:MM" className="border rounded px-1 w-16 text-xs" />
                              <button type="button" className="text-xs text-green-700" onClick={() => manualDurationMut.mutate({ id: t.id, duration: manualTimeVal })}>OK</button>
                              <button type="button" className="text-xs text-gray-500" onClick={() => setManualTimeOpen(null)}>✕</button>
                            </div>
                          ) : (
                            <button type="button" className="text-[10px] text-blue-600 underline mt-1" onClick={() => { setManualTimeOpen(t.id); setManualTimeVal('') }}>Manual time</button>
                          )}
                        </td>
                        <td className="px-4 py-3">
                          <div className="flex flex-wrap gap-1 justify-end">
                            {(canEditTaskRecords || (canEditAssignments && !(isHodSelfCheck && Number(t.employee_id) === Number(scope?.employee_id)))) && t.status !== 'Approved' && (
                              <button onClick={() => setEditTask({ id: t.id, title: t.title, description: t.description || '', due_date: t.due_date || '', employee_id: t.employee_id })} className="text-xs px-2 py-1 border rounded text-blue-600">✏️ Edit</button>
                            )}
                            {canEditAssignments && ['Pending', 'In Progress', 'Rejected'].includes(t.status) && (
                              <button onClick={() => setHoldTask({ id: t.id, title: t.title })} className="text-xs px-2 py-1 border border-orange-400 rounded text-orange-700">⏸ Hold</button>
                            )}
                            {canEditAssignments && t.status === 'On Hold' && (
                              <button onClick={() => unholdTaskMut.mutate(t.id)} disabled={unholdTaskMut.isPending} className="text-xs px-2 py-1 border border-blue-400 rounded text-blue-700">▶ Resume now</button>
                            )}
                            {t.status === 'Done' && canAssignTasks && (
                              <>
                                <button onClick={() => { setApprovalModal({ id: t.id, title: t.title, action: 'approve' }); setApprovalNotes(''); setApprovalPct('') }}
                                  className="text-xs px-2 py-1 bg-green-600 text-white rounded">Approve</button>
                                <button onClick={() => { setApprovalModal({ id: t.id, title: t.title, action: 'reject' }); setApprovalNotes(''); setApprovalPct('') }}
                                  className="text-xs px-2 py-1 bg-red-500 text-white rounded">Reject</button>
                              </>
                            )}
                            {canDeleteHrm && t.status !== 'Approved' && (
                              <button onClick={() => { if (window.confirm('Delete this task?')) cancelOneTimeTaskMut.mutate(t.id) }}
                                className="text-xs px-2 py-1 border rounded text-red-600">🗑 Delete</button>
                            )}
                          </div>
                        </td>
                      </>
                    )}
                  </tr>
                ))}
              </tbody>
            </table>
            </div>
            {filteredTasks.length === 0 && (
              <p className="text-center text-gray-400 py-8 text-sm">No one-time tasks yet.</p>
            )}
          </div>
          )}
        </div>
      )}

      {/* ── HOD VIEW ── */}
      {tab === 'hod' && (
        <div className="space-y-4">
          <div className="flex items-center gap-3 flex-wrap">
            <select value={hodDept} onChange={e => { setHodDept(e.target.value ? +e.target.value : ''); setHodEmp('') }} className="border rounded-lg px-3 py-1.5 text-sm">
              <option value="">Select Department</option>
              {(depts as any[]).map((d: any) => <option key={d.id} value={d.id}>{d.name}</option>)}
            </select>
            {hodDept && (
              <select value={hodEmp} onChange={e => setHodEmp(e.target.value ? +e.target.value : '')} className="border rounded-lg px-3 py-1.5 text-sm">
                <option value="">All Employees</option>
                {hodDeptEmployees.map((e: any) => <option key={e.id} value={e.id}>{e.name}</option>)}
              </select>
            )}
            {hodSubTab === 'responsibilities' && (
              <>
                <input type="date" value={fromDate} onChange={e => setFromDate(e.target.value)} className="border rounded-lg px-3 py-1.5 text-sm" />
                <span className="text-gray-400 text-xs">to</span>
                <input type="date" value={toDate} onChange={e => setToDate(e.target.value)} className="border rounded-lg px-3 py-1.5 text-sm" />
              </>
            )}
            {false /* dwr moved to Reports */ && (
              <input type="date" value={toDate} onChange={e => setToDate(e.target.value)} className="border rounded-lg px-3 py-1.5 text-sm" />
            )}
          </div>
          <div className="flex gap-1 bg-gray-100 p-1 rounded-lg w-fit">
            <button onClick={() => setHodSubTab('responsibilities')}
              className={`px-3 py-1.5 rounded-md text-xs font-medium ${hodSubTab === 'responsibilities' ? 'bg-white text-[#002B5B] shadow-sm' : 'text-gray-500'}`}>
              📋 Responsibilities
            </button>
            <button onClick={() => setHodSubTab('tasks')}
              className={`px-3 py-1.5 rounded-md text-xs font-medium ${hodSubTab === 'tasks' ? 'bg-white text-[#002B5B] shadow-sm' : 'text-gray-500'}`}>
              ✅ Tasks {hodPendingTasks.length > 0 && <span className="ml-1 bg-amber-500 text-white px-1.5 rounded-full">{hodPendingTasks.length}</span>}
            </button>
          </div>
          <p className="text-xs text-gray-500">Daily Working Report moved to the <b>Reports</b> tab.</p>
          {!hodDept && <p className="text-center text-gray-400 py-8 text-sm">Select a department</p>}
          {hodDept && hodSubTab === 'tasks' && (
            <div className="bg-white rounded-xl border overflow-hidden">
              <div className="px-4 py-3 bg-amber-600 text-white font-semibold">Tasks pending approval</div>
              {(hodPendingTasks as any[]).length === 0 ? (
                <p className="text-center text-gray-400 py-8 text-sm">No tasks awaiting approval.</p>
              ) : (
                <table className="w-full text-sm">
                  <thead className="text-gray-400 text-xs uppercase bg-gray-50">
                    <tr>
                      <th className="text-left px-4 py-2">Task</th>
                      <th className="text-left px-4 py-2">Employee</th>
                      <th className="text-left px-4 py-2">Due</th>
                      <th className="text-left px-4 py-2">Time Taken</th>
                      <th className="px-4 py-2 text-right">Actions</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(hodPendingTasks as any[]).map((t: any) => (
                      <tr key={t.id} className="border-t">
                        <td className="px-4 py-3">
                          <p className="font-medium">{t.title}</p>
                          {t.completion_notes && <p className="text-xs text-gray-500 mt-0.5">{t.completion_notes}</p>}
                        </td>
                        <td className="px-4 py-3">{t.employee_name}</td>
                        <td className="px-4 py-3">{t.due_date || '—'}</td>
                        <td className="px-4 py-3 text-xs">
                          <p>{fmtDuration(t.duration_minutes)}</p>
                          <p className="text-gray-400">{fmtDateTime(t.completed_at)}</p>
                        </td>
                        <td className="px-4 py-3">
                          <div className="flex gap-1 justify-end">
                            <button onClick={() => { setApprovalModal({ id: t.id, title: t.title, action: 'approve' }); setApprovalNotes(''); setApprovalPct('') }}
                              className="text-xs px-2 py-1 bg-green-600 text-white rounded">Approve</button>
                            <button onClick={() => { setApprovalModal({ id: t.id, title: t.title, action: 'reject' }); setApprovalNotes(''); setApprovalPct('') }}
                              className="text-xs px-2 py-1 bg-red-500 text-white rounded">Reject</button>
                          </div>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </div>
          )}
          {hodDept && hodSubTab === 'responsibilities' && hodData && (
            <div className="bg-white rounded-xl border overflow-hidden">
              <div className="px-4 py-3 bg-[#002B5B] text-white flex justify-between">
                <span className="font-semibold">{deptName(hodDept)} — Task Dashboard</span>
                <div className="flex gap-3 text-xs text-blue-200 flex-wrap">
                  <span>○ Pending</span><span>✅ Done</span><span>⚠️ Partial</span><span>❌ Missed</span><span>🔴 Blocked</span><span>🏖 Leave</span><span>— N/A</span>
                </div>
              </div>
              <div className="hrm-sticky-scroll">
                <table className="text-xs w-full">
                  <thead>
                    <tr className="bg-gray-50 border-b">
                      <th className="text-left px-3 py-2 sticky left-0 bg-gray-50 z-10 min-w-52">Employee · Task</th>
                      <th className="text-left px-3 py-2 min-w-16">Freq</th>
                      {(hodData.dates || []).map((d: string) => (
                        <th key={d} className="px-1 py-2 text-center min-w-10">
                          <div className="font-semibold">{new Date(d).getDate()}</div>
                          <div className="text-gray-400 font-normal">{new Date(d).toLocaleDateString('en-IN', { weekday: 'short' })}</div>
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {(hodData.responsibilities || []).map((r: any) => (
                      <tr key={r.id} className="border-t hover:bg-gray-50">
                        <td className="px-3 py-2 sticky left-0 bg-white z-10">
                          <p className="font-semibold text-[#002B5B]">{r.employee_name}</p>
                          <p className="text-gray-600">{r.title}</p>
                          <p className="text-[10px] text-indigo-700">{r.linked_to_employee_name ? `Approver: ${r.linked_to_employee_name}` : 'Self-complete'}</p>
                        </td>
                        <td className="px-3 py-2 text-gray-400">{r.frequency}</td>
                        {(hodData.dates || []).map((d: string) => {
                          const dayData = r.dates?.[d] || { status: 'Pending', marked: false }
                          const s = dayData.status
                          const locked = !!dayData.marked
                          const hodCanEdit = canEditAssignments && locked && (dayData.editable !== false)
                          const opts: string[] = s && !(TASK_LOG_STATUSES as readonly string[]).includes(s) ? [s, ...TASK_LOG_STATUSES] : [...TASK_LOG_STATUSES]
                          const hodNote = dayData.hod_edited
                            ? `Corrected by ${dayData.hod_edited_by || 'HOD'}${dayData.hod_edited_role ? ` (${dayData.hod_edited_role})` : ''} at ${dayData.hod_edited_at} · original ${dayData.hod_original_status || 'Pending'}`
                            : ''
                          return (
                            <td key={d} className={`px-1 py-2 text-center ${dayData.hod_edited ? 'bg-blue-100' : ''}`} title={hodNote || undefined}>
                              {hodCanEdit ? (
                                <select
                                  value={s}
                                  onChange={e => handleStatusSelect(r.id, d, e.target.value)}
                                  className={`text-[10px] border rounded px-0.5 py-0.5 max-w-[4.5rem] font-bold ${statusBg(s)}`}
                                  title={hodNote || 'HOD/Admin can change saved status'}>
                                  {opts.map(st => <option key={st} value={st}>{st}</option>)}
                                </select>
                              ) : locked ? (
                                <span
                                  title={`${s} (locked)${dayData.blocker_name ? ` — Blocked by ${dayData.blocker_name}` : ''}`}
                                  className={`inline-flex w-7 h-7 items-center justify-center rounded-full text-xs font-bold ${statusBg(s)}`}>
                                  {statusLabel(s)}
                                </span>
                              ) : (
                                <select
                                  defaultValue=""
                                  onChange={e => { const val = e.target.value; handleStatusSelect(r.id, d, val); e.target.value = '' }}
                                  className="text-[10px] border rounded px-0.5 py-0.5 max-w-[4.5rem] bg-white"
                                  title="Select status">
                                  <option value="">Set</option>
                                  {TASK_LOG_STATUSES.map(st => <option key={st} value={st}>{st}</option>)}
                                </select>
                              )}
                              {dayData.blocker_name && <p className="text-xs text-purple-600 mt-0.5">{dayData.blocker_name}</p>}
                            </td>
                          )
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div className="px-4 py-2 border-t bg-gray-50 text-xs text-gray-500">
                Select a status for each day. Employees cannot change after save; HOD/Admin can update a saved status if needed (corrected cells are shaded blue and audited). Leave is applied from the Employee Check header; use N/A for not-applicable days.
              </div>
            </div>
          )}
        </div>
      )}

      
      {/* ── HIERARCHY ── */}
      {tab === 'hierarchy' && (
        <div className="space-y-4">
          <div className={`rounded-lg border px-3 py-2 text-xs ${canManageOrg ? 'bg-green-50 border-green-200 text-green-900' : 'bg-slate-50 border-slate-200 text-slate-700'}`}>
            {canManageOrg
              ? 'Admin: edit the pictorial chart boxes (rename, add child, remove), then Save chart. You can also save reporting lines from the chart, change HOD names, and change who each employee reports to under Employees / Reports to.'
              : 'Full company chart — HOD can expand or collapse every branch (view only). Only Admin can edit chart boxes, reporting lines, or HOD names.'}
          </div>
          <OrgChart
            employees={(orgHierarchy?.employees_flat?.length ? orgHierarchy.employees_flat : allEmps) as any[]}
            canApply={canManageOrg}
            initialChart={orgHierarchy?.org_chart || null}
            onApplied={() => qc.invalidateQueries({ queryKey: ['hrm-hierarchy'] })}
            onChartSaved={() => qc.invalidateQueries({ queryKey: ['hrm-hierarchy'] })}
          />
          <div className="bg-white rounded-xl border p-4">
            <h3 className="font-semibold text-gray-800 mb-2">{t(lang, 'hierarchy')}</h3>
            <p className="text-xs text-gray-500 mb-3">Organization departments, HOD assignment, and employee reporting structure</p>
            <div className="grid md:grid-cols-2 gap-4">
              <div>
                <h4 className="text-sm font-semibold text-[#002B5B] mb-2">Departments & HOD{canManageOrg ? ' (edit)' : ''}</h4>
                <ul className="space-y-2 text-sm">
                  {((orgHierarchy?.departments_flat) || depts as any[]).map((d: any) => (
                    <li key={d.id} className="border rounded-lg p-2">
                      <div className="font-medium">{d.name}</div>
                      <div className="text-xs text-gray-500">HOD: {d.hod_name || '—'} · Parent dept: {d.parent_department_id || '—'}</div>
                      {canManageOrg && (
                        <div className="flex gap-2 mt-1">
                          <input defaultValue={d.hod_name || ''} id={`hod-${d.id}`} className="border rounded px-1 py-0.5 text-xs flex-1" placeholder="HOD name" />
                          <button className="text-xs text-blue-600" onClick={() => {
                            const el = document.getElementById(`hod-${d.id}`) as HTMLInputElement
                            api.patch('/hrm/hierarchy/department', { department_id: d.id, hod_name: el?.value }).then(() => qc.invalidateQueries({ queryKey: ['hrm-hierarchy'] }))
                          }}>Save HOD</button>
                        </div>
                      )}
                    </li>
                  ))}
                </ul>
              </div>
              <div>
                <h4 className="text-sm font-semibold text-[#002B5B] mb-2">Change reporting structure{canManageOrg ? '' : ' (view)'}</h4>
                <p className="text-[10px] text-gray-500 mb-2">Each employee’s manager. Admin changes take effect immediately on Employee Check and HOD views.</p>
                <ul className="space-y-2 text-sm max-h-96 overflow-auto">
                  {((orgHierarchy?.employees_flat) || allEmps as any[]).map((e: any) => {
                    const manager = ((orgHierarchy?.employees_flat) || allEmps as any[]).find((x: any) => Number(x.id) === Number(e.reports_to_employee_id))
                    return (
                    <li key={e.id} className="border rounded-lg p-2 flex flex-wrap gap-2 items-center">
                      <span className="font-medium">{e.name}</span>
                      <span className="text-xs text-gray-400">{e.emp_code} · {e.department_name}</span>
                      {canManageOrg ? (
                        <select className="border rounded text-xs ml-auto" defaultValue={e.reports_to_employee_id || ''}
                          onChange={ev => api.patch('/hrm/hierarchy/reporting', { employee_id: e.id, reports_to_employee_id: ev.target.value ? +ev.target.value : null }).then(() => qc.invalidateQueries({ queryKey: ['hrm-hierarchy'] }))}>
                          <option value="">Reports to…</option>
                          {(allEmps as any[]).filter((x: any) => x.id !== e.id).map((m: any) => (
                            <option key={m.id} value={m.id}>{m.name}</option>
                          ))}
                        </select>
                      ) : (
                        <span className="text-xs text-gray-600 ml-auto">Reports to: {manager?.name || '—'}</span>
                      )}
                    </li>
                    )
                  })}
                </ul>
              </div>
            </div>
          </div>
        </div>
      )}


      {/* ── ISSUES ── */}
      {tab === 'issues' && (
        <div className="space-y-4">
          <div className="flex items-center justify-between gap-2 flex-wrap">
            <div className="flex gap-2 flex-wrap items-center">
              {!isEmployeeScope && (
                <select value={selDept} onChange={e => setSelDept(e.target.value ? +e.target.value : '')} className="border rounded-lg px-3 py-1.5 text-sm">
                  <option value="">All Departments</option>
                  {(depts as any[]).map((d: any) => <option key={d.id} value={d.id}>{d.name}</option>)}
                </select>
              )}
              <select value={issueStatusFilter} onChange={e => setIssueStatusFilter(e.target.value)} className="border rounded-lg px-3 py-1.5 text-sm">
                <option value="">All Statuses</option>
                {ISSUE_STATUSES.map(s => <option key={s} value={s}>{s}</option>)}
              </select>
              <input type="date" value={fromDate} onChange={e => setFromDate(e.target.value)} className="border rounded-lg px-3 py-1.5 text-sm" />
              <input type="date" value={toDate} onChange={e => setToDate(e.target.value)} className="border rounded-lg px-3 py-1.5 text-sm" />
              <input
                value={issueQ}
                onChange={e => setIssueQ(e.target.value)}
                placeholder="Search title, employee, ID…"
                className="border rounded-lg px-3 py-1.5 text-sm min-w-[12rem]"
              />
            </div>
            <button onClick={() => { setIssueForm(f => ({ ...f, status: 'Pending' })); setShowIssueForm(true) }} className="px-4 py-2 bg-red-600 text-white rounded-lg text-sm font-medium">+ Record Fault</button>
          </div>

          {(showIssueForm || editIssue) && (
            <div className="bg-white rounded-xl border p-4 space-y-3">
              <div className="flex justify-between items-center">
                <h3 className="font-semibold text-gray-700">{editIssue ? `✏️ Edit Fault #${editIssue.id}` : '⚠️ Record Fault'}</h3>
                <button type="button" onClick={() => { setShowIssueForm(false); setEditIssue(null); stopIssueVoice() }} className="text-gray-400 text-sm">Close</button>
              </div>
              <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                <div className="md:col-span-1">
                  <label className="text-xs text-gray-500">Employee * (active users)</label>
                  <input
                    value={issueEmpSearch}
                    onChange={e => setIssueEmpSearch(e.target.value)}
                    placeholder="Search name, email, phone, ID…"
                    className="w-full border rounded px-2 py-1.5 text-sm mt-1"
                  />
                  <select
                    value={(editIssue || issueForm).subject_user_id || (editIssue || issueForm).employee_id || ''}
                    onChange={e => {
                      const v = e.target.value
                      const u = (issueUsers as any[]).find((x: any) => String(x.id) === v)
                        || (issueUsersForFilter as any[]).find((x: any) => String(x.id) === v)
                      if (editIssue) {
                        setEditIssue((f: any) => ({
                          ...f,
                          subject_user_id: v ? +v : null,
                          employee_id: u?.employee_id || f.employee_id,
                          subject_user_name: u?.display_name,
                        }))
                      } else {
                        setIssueForm(f => ({
                          ...f,
                          subject_user_id: v,
                          employee_id: u?.employee_id || '',
                        }))
                      }
                    }}
                    className="w-full border rounded px-2 py-1.5 text-sm mt-1"
                  >
                    <option value="">Select employee / user</option>
                    {(issueUsers as any[]).length > 0
                      ? (issueUsers as any[]).map((u: any) => (
                          <option key={u.id} value={u.id}>{u.search_label || u.display_name}</option>
                        ))
                      : (issueUsersForFilter as any[]).map((u: any) => (
                          <option key={u.id} value={u.id}>{u.search_label || u.display_name}</option>
                        ))}
                    {/* Fallback HR employees not linked as users */}
                    {pickerEmps.map((e: any) => (
                      <option key={`e-${e.id}`} value={`emp:${e.id}`}>{e.name} (HR · {e.emp_code || e.id})</option>
                    ))}
                  </select>
                </div>
                <div>
                  <label className="text-xs text-gray-500">Caused By (active users)</label>
                  <input
                    value={issueCauseSearch}
                    onChange={e => setIssueCauseSearch(e.target.value)}
                    placeholder="Search caused-by…"
                    className="w-full border rounded px-2 py-1.5 text-sm mt-1"
                  />
                  <select
                    value={(editIssue || issueForm).caused_by_user_id || ''}
                    onChange={e => {
                      const v = e.target.value
                      if (editIssue) setEditIssue((f: any) => ({ ...f, caused_by_user_id: v ? +v : null }))
                      else setIssueForm(f => ({ ...f, caused_by_user_id: v }))
                    }}
                    className="w-full border rounded px-2 py-1.5 text-sm mt-1"
                  >
                    <option value="">None / same person ok</option>
                    {(issueUsers as any[]).concat(issueUsersForFilter as any[]).filter((u: any, i: number, a: any[]) => a.findIndex(x => x.id === u.id) === i).map((u: any) => (
                      <option key={u.id} value={u.id}>{u.search_label || u.display_name}</option>
                    ))}
                  </select>
                </div>
                <div>
                  <label className="text-xs text-gray-500">Recorded By</label>
                  <input
                    value={editIssue ? (editIssue.recorded_by || recordedByName) : recordedByName}
                    readOnly
                    className="w-full border rounded px-2 py-1.5 text-sm mt-1 bg-gray-50 text-gray-600 cursor-not-allowed"
                    title="Always the logged-in user — not editable"
                  />
                </div>
                <div>
                  <label className="text-xs text-gray-500">Issue Type</label>
                  <select
                    value={(editIssue || issueForm).issue_type}
                    onChange={e => editIssue ? setEditIssue((f: any) => ({ ...f, issue_type: e.target.value })) : setIssueForm(f => ({ ...f, issue_type: e.target.value }))}
                    className="w-full border rounded px-2 py-1.5 text-sm mt-1"
                  >
                    {ISSUE_TYPES.map(t => <option key={t}>{t}</option>)}
                  </select>
                </div>
                <div>
                  <label className="text-xs text-gray-500">Severity</label>
                  <select
                    value={(editIssue || issueForm).severity}
                    onChange={e => editIssue ? setEditIssue((f: any) => ({ ...f, severity: e.target.value })) : setIssueForm(f => ({ ...f, severity: e.target.value }))}
                    className="w-full border rounded px-2 py-1.5 text-sm mt-1"
                  >
                    {SEVERITIES.map(s => <option key={s}>{s}</option>)}
                  </select>
                </div>
                <div>
                  <label className="text-xs text-gray-500">Status</label>
                  <select
                    value={(editIssue || issueForm).status || 'Open'}
                    onChange={e => editIssue ? setEditIssue((f: any) => ({ ...f, status: e.target.value })) : setIssueForm(f => ({ ...f, status: e.target.value }))}
                    className="w-full border rounded px-2 py-1.5 text-sm mt-1"
                    disabled={!canChangeIssueStatus && !!editIssue}
                  >
                    {ISSUE_STATUSES.map(s => <option key={s}>{s}</option>)}
                  </select>
                </div>
                <div className="md:col-span-2">
                  <div className="flex items-center justify-between gap-2">
                    <label className="text-xs text-gray-500">Issue Title *</label>
                    <button type="button" onClick={() => startIssueVoice('title')}
                      className={`text-xs px-2 py-0.5 rounded border ${issueListening && issueVoiceTarget === 'title' ? 'bg-red-100 border-red-300 text-red-700' : 'bg-white'}`}>
                      🎤 {issueListening && issueVoiceTarget === 'title' ? 'Pause' : 'Voice'}
                    </button>
                  </div>
                  <input
                    value={(editIssue || issueForm).title || ''}
                    onChange={e => editIssue ? setEditIssue((f: any) => ({ ...f, title: e.target.value })) : setIssueForm(f => ({ ...f, title: e.target.value }))}
                    className="w-full border rounded px-2 py-1.5 text-sm mt-1"
                  />
                </div>
                <div className="md:col-span-3">
                  <div className="flex items-center justify-between gap-2">
                    <label className="text-xs text-gray-500">Description</label>
                    <button type="button" onClick={() => startIssueVoice('description')}
                      className={`text-xs px-2 py-0.5 rounded border ${issueListening && issueVoiceTarget === 'description' ? 'bg-red-100 border-red-300 text-red-700' : 'bg-white'}`}>
                      🎤 {issueListening && issueVoiceTarget === 'description' ? 'Pause' : 'Dictate'}
                    </button>
                  </div>
                  <textarea
                    value={(editIssue || issueForm).description || ''}
                    onChange={e => editIssue ? setEditIssue((f: any) => ({ ...f, description: e.target.value })) : setIssueForm(f => ({ ...f, description: e.target.value }))}
                    rows={3}
                    className="w-full border rounded px-2 py-1.5 text-sm mt-1"
                  />
                  {issueVoiceStatus && <p className="text-[11px] text-blue-700 mt-1">{issueVoiceStatus}</p>}
                </div>
              </div>
              {editIssue && canEditIssues && (
                <div className="grid md:grid-cols-2 gap-2 text-xs border-t pt-3">
                  <div className="flex gap-1">
                    <input value={issueComment} onChange={e => setIssueComment(e.target.value)} placeholder="Add comment…" className="flex-1 border rounded px-2 py-1.5" />
                    <button type="button" disabled={!issueComment.trim()} onClick={() => commentIssueMut.mutate({ id: editIssue.id, text: issueComment })}
                      className="px-2 py-1 bg-gray-800 text-white rounded disabled:opacity-50">Comment</button>
                  </div>
                  <div className="flex gap-1">
                    <input value={issueAttachmentName} onChange={e => setIssueAttachmentName(e.target.value)} placeholder="Attachment file name…" className="flex-1 border rounded px-2 py-1.5" />
                    <button type="button" disabled={!issueAttachmentName.trim()} onClick={() => attachIssueMut.mutate({ id: editIssue.id, file_name: issueAttachmentName })}
                      className="px-2 py-1 border rounded disabled:opacity-50">Attach</button>
                  </div>
                </div>
              )}
              <div className="flex gap-2 flex-wrap">
                {!editIssue ? (
                  <button
                    onClick={() => {
                      const f = issueForm
                      const payload: any = {
                        title: f.title,
                        description: f.description,
                        issue_type: f.issue_type,
                        severity: f.severity,
                        status: 'Pending',
                      }
                      if (String(f.subject_user_id).startsWith('emp:')) {
                        payload.employee_id = +String(f.subject_user_id).replace('emp:', '')
                      } else if (f.subject_user_id) {
                        payload.subject_user_id = +f.subject_user_id
                        if (f.employee_id) payload.employee_id = +f.employee_id
                      } else if (f.employee_id) {
                        payload.employee_id = +f.employee_id
                      }
                      if (f.caused_by_user_id) payload.caused_by_user_id = +f.caused_by_user_id
                      createIssueMut.mutate(payload)
                    }}
                    disabled={
                      !(issueForm.subject_user_id || issueForm.employee_id) || !issueForm.title || createIssueMut.isPending
                    }
                    className="px-4 py-2 bg-red-600 text-white rounded-lg text-sm disabled:opacity-50"
                  >
                    Record
                  </button>
                ) : canEditIssues ? (
                  <button
                    onClick={() => {
                      const f = editIssue
                      const data: any = {
                        title: f.title,
                        description: f.description,
                        issue_type: f.issue_type,
                        severity: f.severity,
                        status: f.status,
                      }
                      if (f.subject_user_id) data.subject_user_id = +f.subject_user_id
                      if (f.employee_id) data.employee_id = +f.employee_id
                      if (f.caused_by_user_id) data.caused_by_user_id = +f.caused_by_user_id
                      updateIssueMut.mutate({ id: f.id, data })
                    }}
                    className="px-4 py-2 bg-[#002B5B] text-white rounded-lg text-sm"
                  >
                    Save Changes
                  </button>
                ) : null}
                <button onClick={() => { setShowIssueForm(false); setEditIssue(null); stopIssueVoice() }} className="px-4 py-2 border rounded-lg text-sm">Cancel</button>
              </div>
            </div>
          )}

          <div className="bg-white rounded-xl border hrm-sticky-scroll">
            <table className="w-full text-sm min-w-[720px]">
              <thead className="bg-gray-50 text-xs text-gray-500">
                <tr>
                  <th className="text-left px-3 py-2">Employee</th>
                  <th className="text-left px-3 py-2">Issue Title</th>
                  <th className="text-left px-3 py-2">Caused By</th>
                  <th className="text-left px-3 py-2">Recorded By</th>
                  <th className="text-left px-3 py-2">Status</th>
                  <th className="text-left px-3 py-2">Created</th>
                  <th className="text-left px-3 py-2">Updated</th>
                  <th className="text-left px-3 py-2">Actions</th>
                </tr>
              </thead>
              <tbody>
                {(issues as any[]).map((issue: any) => {
                  const empName = issue.display_employee || issue.employee_name || '—'
                  const causeName = issue.display_caused_by || issue.caused_by_name || '—'
                  const showRec = issue.show_recorded_by !== false && issue.recorded_by
                    && (issue.recorded_by || '').toLowerCase() !== (empName || '').toLowerCase()
                  const st = issue.status === 'Resolved' ? 'Resolve' : issue.status
                  return (
                    <tr key={issue.id} className="border-t hover:bg-gray-50">
                      <td className="px-3 py-2 font-medium text-gray-800">
                        {empName}
                        <div className="text-[10px] text-gray-400">{issue.department_name}</div>
                      </td>
                      <td className="px-3 py-2">
                        <div className="font-medium text-gray-700">{issue.title}</div>
                        {issue.description && <div className="text-[11px] text-gray-400 line-clamp-1">{issue.description}</div>}
                      </td>
                      <td className="px-3 py-2 text-purple-700 text-xs">{causeName}</td>
                      <td className="px-3 py-2 text-xs text-gray-600">{showRec ? issue.recorded_by : '—'}</td>
                      <td className="px-3 py-2">
                        <span className={`text-xs px-2 py-0.5 rounded-full font-medium ${issueStatusStyle(st)}`}>{st}</span>
                      </td>
                      <td className="px-3 py-2 text-xs text-gray-500 whitespace-nowrap">{fmtDate(issue.created_at || issue.issue_date)}</td>
                      <td className="px-3 py-2 text-xs text-gray-500 whitespace-nowrap">{fmtDateTime(issue.updated_at || issue.created_at || '')}</td>
                      <td className="px-3 py-2">
                        <div className="flex flex-wrap gap-1">
                          {canEditIssues && (
                            <button type="button" onClick={() => { setEditIssue({ ...issue }); setShowIssueForm(false) }}
                              className="text-xs px-2 py-0.5 border rounded hover:bg-gray-100">Edit</button>
                          )}
                          <button type="button" onClick={() => openIssueHistory(issue.id)}
                            className="text-xs px-2 py-0.5 border rounded hover:bg-gray-100">History</button>
                          {canChangeIssueStatus && st === 'Open' && (
                            <>
                              <button type="button" onClick={() => statusIssueMut.mutate({ id: issue.id, status: 'Hold' })}
                                className="text-xs px-2 py-0.5 rounded bg-orange-100 text-orange-800">Hold</button>
                              <button type="button" onClick={() => {
                                const res = prompt('Resolution notes (optional):') ?? ''
                                resolveIssueMut.mutate({ id: issue.id, res })
                              }} className="text-xs px-2 py-0.5 rounded bg-green-600 text-white">Resolve</button>
                            </>
                          )}
                          {canChangeIssueStatus && st === 'Hold' && (
                            <button type="button" onClick={() => statusIssueMut.mutate({ id: issue.id, status: 'Open' })}
                              className="text-xs px-2 py-0.5 rounded bg-blue-100 text-blue-800">Reopen</button>
                          )}
                          {(st === 'Pending' || st === 'Disputed' || st === 'Open') && Number(issue.employee_id) === Number(scope?.employee_id) && (
                            <>
                              <button type="button" className="text-xs px-2 py-0.5 rounded bg-green-700 text-white" onClick={() => {
                                const reason = window.prompt('Accept fault. Reason is optional — leave blank to accept.') ?? ''
                                api.post(`/hrm/issues/${issue.id}/accept`, { resolution: reason }).then(() => invalidateIssues()).catch((e: any) => alert(e?.response?.data?.detail || 'Could not accept'))
                              }}>Accept</button>
                              <button type="button" className="text-xs px-2 py-0.5 rounded bg-amber-600 text-white" onClick={() => {
                                const reply = window.prompt('Dispute — your reply goes to the person who recorded this')
                                if (!reply || !reply.trim()) return
                                api.post(`/hrm/issues/${issue.id}/dispute`, { resolution: reply.trim() }).then(() => invalidateIssues()).catch((e: any) => alert(e?.response?.data?.detail || 'Could not dispute'))
                              }}>Dispute</button>
                            </>
                          )}
                          {(canChangeIssueStatus || String(issue.recorded_by || '') === String(authUser?.full_name || authUser?.username || '')) && st !== 'Cancel' && st !== 'Resolve' && st !== 'Accepted' && (
                            <button type="button" onClick={() => {
                              if (confirm('Cancel this fault? It stays in Work Tracker history and is not counted.')) statusIssueMut.mutate({ id: issue.id, status: 'Cancel' })
                            }} className="text-xs px-2 py-0.5 rounded bg-red-50 text-red-700">Cancel Fault</button>
                          )}
                        </div>
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
            {(issues as any[]).length === 0 && <p className="text-center text-gray-400 py-8 text-sm">No issues found.</p>}
          </div>

          {showHistoryId && (
            <div className="bg-white rounded-xl border p-4">
              <div className="flex justify-between items-center mb-2">
                <h4 className="text-sm font-semibold">Audit trail · Issue #{showHistoryId}</h4>
                <button type="button" className="text-xs text-gray-500" onClick={() => setShowHistoryId(null)}>Close</button>
              </div>
              <ul className="space-y-1 max-h-48 overflow-auto text-xs">
                {issueHistory.map((h: any) => (
                  <li key={h.id} className="border-b border-gray-50 py-1">
                    <span className="text-gray-400">{h.created_at}</span>{' '}
                    <b>{h.action}</b>
                    {h.field_name ? ` · ${h.field_name}` : ''}
                    {h.previous_value || h.new_value ? (
                      <span className="text-gray-600">: {h.previous_value || '∅'} → {h.new_value || '∅'}</span>
                    ) : null}
                    <span className="text-gray-400"> · {h.user_name || 'system'}</span>
                  </li>
                ))}
                {issueHistory.length === 0 && <li className="text-gray-400">No history yet.</li>}
              </ul>
            </div>
          )}
        </div>
      )}

      {/* ── APPRAISAL ── */}
      {tab === 'appraisal' && (
        <div className="space-y-4">
          <div className="flex items-center gap-3 flex-wrap">
            {!isEmployeeScope ? (
              <select value={appraisalEmp} onChange={e => setAppraisalEmp(e.target.value ? +e.target.value : '')} className="border rounded-lg px-3 py-1.5 text-sm">
                <option value="">Select Employee</option>
                {pickerEmps.map((e: any) => <option key={e.id} value={e.id}>{e.name} — {e.department_name || '—'}</option>)}
              </select>
            ) : (
              <span className="text-sm font-medium text-gray-700">Your appraisal</span>
            )}
            <input type="date" value={appraisalFrom} onChange={e => setAppraisalFrom(e.target.value)} className="border rounded-lg px-3 py-1.5 text-sm" />
            <span className="text-gray-400 text-xs">to</span>
            <input type="date" value={appraisalTo} onChange={e => setAppraisalTo(e.target.value)} className="border rounded-lg px-3 py-1.5 text-sm" />
          </div>
          {!appraisalEmp && <p className="text-center text-gray-400 py-8 text-sm">Select an employee to view appraisal</p>}
          {appraisalData && (
            <div className="space-y-4">
              {/* Header */}
              <div className="bg-[#002B5B] text-white rounded-xl p-4">
                <h3 className="font-bold text-lg">{appraisalData.employee?.name}</h3>
                <p className="text-blue-200 text-sm">{appraisalData.employee?.department_name} · {appraisalData.employee?.designation}</p>
                <p className="text-blue-300 text-xs mt-1">{appraisalData.period?.from} to {appraisalData.period?.to}</p>
              </div>
              {/* Responsibility summary */}
              <div className="grid grid-cols-3 md:grid-cols-6 gap-3">
                {[
                  ['Resp. Total', appraisalData.task_summary?.total, 'text-gray-700'],
                  ['Done ✅', appraisalData.task_summary?.done, 'text-green-600'],
                  ['Partial ⚠️', appraisalData.task_summary?.partial, 'text-amber-600'],
                  ['Missed ❌', appraisalData.task_summary?.missed, 'text-red-600'],
                  ['Blocked 🔴', appraisalData.task_summary?.blocked, 'text-purple-600'],
                  ['Resp. Score', `${appraisalData.task_summary?.responsibility_performance_pct ?? appraisalData.task_summary?.performance_pct}%`, 'text-blue-600'],
                ].map(([l, v, c]) => (
                  <div key={l as string} className="bg-white rounded-xl border p-3 text-center">
                    <p className={`text-xl font-bold ${c}`}>{v}</p>
                    <p className="text-xs text-gray-400 mt-1">{l}</p>
                  </div>
                ))}
              </div>
              {appraisalData.one_time_summary?.total > 0 && (
                <div className="bg-white rounded-xl border p-4 space-y-3">
                  <h4 className="font-semibold text-[#002B5B]">✅ One-Time Tasks (impacts score)</h4>
                  <div className="grid grid-cols-2 md:grid-cols-4 gap-3 text-center text-sm">
                    <div><p className="text-xl font-bold text-green-600">{appraisalData.one_time_summary.approved_on_time}</p><p className="text-xs text-gray-400">On time ✅</p></div>
                    <div><p className="text-xl font-bold text-amber-600">{appraisalData.one_time_summary.awaiting_approval}</p><p className="text-xs text-gray-400">Awaiting HOD</p></div>
                    <div><p className="text-xl font-bold text-red-600">{appraisalData.one_time_summary.overdue + appraisalData.one_time_summary.pending}</p><p className="text-xs text-gray-400">Pending / Overdue</p></div>
                    <div><p className="text-xl font-bold text-red-700">{appraisalData.one_time_summary.rejected}</p><p className="text-xs text-gray-400">Rejected</p></div>
                  </div>
                  <p className="text-sm text-center">
                    Task score: <b className={appraisalData.one_time_summary.performance_pct >= 80 ? 'text-green-600' : appraisalData.one_time_summary.performance_pct >= 50 ? 'text-amber-600' : 'text-red-600'}>
                      {appraisalData.one_time_summary.performance_pct}%
                    </b>
                    {' · '}Combined: <b className="text-[#002B5B]">{appraisalData.task_summary?.performance_pct}%</b>
                  </p>
                </div>
              )}
              {/* Issues */}
              {appraisalData.issues?.length > 0 && (
                <div className="bg-white rounded-xl border p-4">
                  <h4 className="font-semibold text-red-600 mb-2">⚠️ Issues Recorded ({appraisalData.issues.length})</h4>
                  <table className="w-full text-xs">
                    <thead><tr className="text-gray-400 border-b"><th className="text-left py-1">Date</th><th className="text-left py-1">Type</th><th className="text-left py-1">Severity</th><th className="text-left py-1">Title</th><th className="text-left py-1">Status</th></tr></thead>
                    <tbody>{appraisalData.issues.map((i: any) => (
                      <tr key={i.id} className="border-t">
                        <td className="py-1.5">{i.issue_date}</td>
                        <td className="py-1.5">{i.issue_type}</td>
                        <td className={`py-1.5 font-medium ${i.severity === 'Major' ? 'text-red-600' : i.severity === 'Moderate' ? 'text-amber-600' : 'text-yellow-600'}`}>{i.severity}</td>
                        <td className="py-1.5">{i.title}</td>
                        <td className="py-1.5"><span className={`px-1.5 py-0.5 rounded text-xs ${i.status === 'Resolved' ? 'bg-green-100 text-green-700' : 'bg-red-100 text-red-700'}`}>{i.status}</span></td>
                      </tr>
                    ))}</tbody>
                  </table>
                </div>
              )}
              {/* Blockers caused */}
              {appraisalData.blockers_caused?.length > 0 && (
                <div className="bg-white rounded-xl border p-4">
                  <h4 className="font-semibold text-purple-600 mb-2">🔴 Blockers caused — blocked others&apos; work ({appraisalData.blockers_caused.length})</h4>
                  <table className="w-full text-xs">
                    <thead><tr className="text-gray-400 border-b"><th className="text-left py-1">Date</th><th className="text-left py-1">Affected Employee</th><th className="text-left py-1">Task</th><th className="text-left py-1">Reason</th></tr></thead>
                    <tbody>{appraisalData.blockers_caused.map((b: any, i: number) => (
                      <tr key={i} className="border-t">
                        <td className="py-1.5">{b.log_date}</td>
                        <td className="py-1.5 font-medium">{b.affected_employee}</td>
                        <td className="py-1.5">{b.task_title}</td>
                        <td className="py-1.5 text-gray-500">{b.blocker_reason || '—'}</td>
                      </tr>
                    ))}</tbody>
                  </table>
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {/* ── REPORTS (Daily Working Report + Performance) ── */}
      {tab === 'reports' && (
        <div className="space-y-4">
          <div className="flex gap-1 bg-gray-100 rounded-lg p-1 w-fit flex-wrap">
            {([
              ['monitor', 'Attendance Monitor'],
              ['attendance', 'Attendance & Time'],
              ['dwr', 'Daily Working Report'],
              ['hours', 'Working Hours'],
              ['performance', 'Responsibilities Performance'],
              ['tasks', 'Tasks Performance'],
              ['faults', 'Faults'],
              ['appraisal', 'Appraisal'],
            ] as const).map(([key, label]) => (
              <button key={key} type="button" onClick={() => setReportsSubTab(key)}
                className={`px-3 py-1.5 rounded-md text-xs font-medium ${reportsSubTab === key ? 'bg-white text-[#002B5B] shadow-sm' : 'text-gray-500'}`}>
                {label}
              </button>
            ))}
          </div>

          <div className="flex flex-wrap items-end gap-2 bg-white border rounded-xl p-3">
            {!isEmployeeScope && !isHodSelfCheck && (
              <div>
                <label className="text-[10px] text-gray-400 block">Department</label>
                <select value={reportsDept} onChange={e => setReportsDept(e.target.value ? +e.target.value : '')} className="border rounded-lg px-3 py-1.5 text-sm">
                  <option value="">All Departments</option>
                  {(depts as any[]).map((d: any) => <option key={d.id} value={d.id}>{d.name}</option>)}
                </select>
              </div>
            )}
            {!isEmployeeScope && (
              <div>
                <label className="text-[10px] text-gray-400 block">Employee</label>
                <select value={reportsEmp} onChange={e => setReportsEmp(e.target.value ? +e.target.value : '')} className="border rounded-lg px-3 py-1.5 text-sm">
                  <option value="">All in scope</option>
                  {pickerEmps.map((e: any) => <option key={e.id} value={e.id}>{e.name}</option>)}
                </select>
              </div>
            )}
            <div>
              <label className="text-[10px] text-gray-400 block">From</label>
              <input type="date" value={fromDate} onChange={e => setFromDate(e.target.value)} className="border rounded-lg px-3 py-1.5 text-sm" />
            </div>
            <div>
              <label className="text-[10px] text-gray-400 block">To</label>
              <input type="date" value={toDate} onChange={e => setToDate(e.target.value)} className="border rounded-lg px-3 py-1.5 text-sm" />
            </div>
            <button type="button" className="px-3 py-1.5 border rounded-lg text-xs" onClick={() => {
              const y = new Date(); y.setDate(y.getDate() - 1)
              const iso = y.toISOString().slice(0, 10)
              setFromDate(iso); setToDate(iso)
            }}>Yesterday</button>
            <button type="button" className="px-3 py-1.5 border rounded-lg text-xs" onClick={() => {
              const now = new Date()
              const day = now.getDay()
              const monday = new Date(now); monday.setDate(now.getDate() - ((day + 6) % 7))
              setFromDate(monday.toISOString().slice(0, 10)); setToDate(now.toISOString().slice(0, 10))
            }}>This week</button>
            {canManageOrg && reportsEmp && (
              <button type="button" className="px-3 py-1.5 border rounded-lg text-xs" onClick={() => setShowHolidays(true)}>
                Holidays for this period
              </button>
            )}
          </div>
          <p className="text-[11px] text-gray-500">These filters apply to every report below. Free time = office time − working time.</p>

          {reportsSubTab === 'monitor' && (canManageOrg || canEditAssignments) && (
            <AttendanceMonitorReport
              depts={depts as any[]}
              emps={pickerEmps as any[]}
              onOpenDwr={(employeeId, d) => {
                setReportsEmp(employeeId)
                setFromDate(d)
                setToDate(d)
                setReportsSubTab('dwr')
              }}
            />
          )}
          {reportsSubTab === 'monitor' && !(canManageOrg || canEditAssignments) && (
            <div className="text-sm text-amber-800 bg-amber-50 border border-amber-200 rounded-lg p-3">
              Attendance Monitor is available to Sir, HR and Admin only.
            </div>
          )}
          {reportsSubTab === 'attendance' && (
            <AttendanceReport employeeId={reportEmpId} departmentId={reportDeptId} from={fromDate} to={toDate} />
          )}
          {reportsSubTab === 'dwr' && <DwrReport employeeId={reportEmpId} departmentId={reportDeptId} from={fromDate} to={toDate} />}
          {reportsSubTab === 'hours' && <WorkingHoursReport employeeId={reportEmpId} departmentId={reportDeptId} from={fromDate} to={toDate} />}
          {reportsSubTab === 'faults' && (
            <div className="bg-white rounded-xl border p-4 text-sm">
              <p className="font-semibold text-gray-700 mb-2">Faults</p>
              <p className="text-xs text-gray-500 mb-3">Issues and blocks recorded for the selected people. Open the Issues tab to update a fault.</p>
              {(issues as any[]).filter((i: any) => {
                const st = String(i.status || '')
                if (!['Open', 'Resolve', 'Resolved', 'Accepted'].includes(st)) return false
                const day = String(i.issue_date || i.created_at || '').slice(0, 10)
                if (day && (day < fromDate || day > toDate)) return false
                if (reportEmpId && Number(i.employee_id) !== Number(reportEmpId)) return false
                return true
              }).map((i: any) => (
                <div key={i.id} className="border-t py-2 text-xs">
                  <span className="font-medium">{i.title}</span>
                  <span className="text-gray-500"> · {i.employee_name || ''} · {i.severity || ''} · {i.status || ''}</span>
                </div>
              ))}
            </div>
          )}
          {reportsSubTab === 'appraisal' && (
            <div className="bg-white rounded-xl border p-4 text-sm space-y-3">
              <p className="font-semibold text-gray-800">Appraisal {appraisalData?.employee?.name ? `· ${appraisalData.employee.name}` : ''}</p>
              <p className="text-xs text-gray-500">Uses the employee and dates selected above. Contribution = Appraisal Weightage × Achieved ÷ 100.</p>
              {!reportEmpId && <p className="text-xs text-amber-700">Select one employee to see the appraisal.</p>}
              {appraisalData?.appraisal_rows && (
                <table className="w-full text-xs">
                  <thead className="bg-gray-50 text-gray-500">
                    <tr>
                      <th className="text-left px-2 py-1">Category</th>
                      <th className="text-right px-2 py-1">Appraisal Weightage %</th>
                      <th className="text-right px-2 py-1">Achieved %</th>
                      <th className="text-right px-2 py-1">Final Contribution %</th>
                    </tr>
                  </thead>
                  <tbody>
                    {appraisalData.appraisal_rows.map((row: any) => (
                      <tr key={row.category} className="border-t">
                        <td className="px-2 py-1">{row.category}</td>
                        <td className="px-2 py-1 text-right">{row.appraisal_weightage_pct}</td>
                        <td className="px-2 py-1 text-right">{row.achieved_pct}</td>
                        <td className="px-2 py-1 text-right">{row.final_contribution_pct}</td>
                      </tr>
                    ))}
                    <tr className="border-t font-semibold">
                      <td className="px-2 py-1" colSpan={3}>Total Appraisal %</td>
                      <td className="px-2 py-1 text-right">{appraisalData.total_appraisal_pct}</td>
                    </tr>
                  </tbody>
                </table>
              )}
            </div>
          )}

          {reportsSubTab === 'tasks' && (
        <div className="space-y-4">
          <div className="bg-white rounded-xl border overflow-hidden">
            <div className="px-4 py-3 bg-[#002B5B] text-white flex justify-between items-center flex-wrap gap-2">
              <h3 className="font-semibold">{t(lang, 'taskReport')}</h3>
            </div>
            <div className="hrm-sticky-scroll">
              <table className="w-full text-xs">
                <thead className="bg-gray-50 text-gray-500">
                  <tr>
                    <th className="text-left px-3 py-2">Task</th>
                    <th className="text-left px-3 py-2">{t(lang, 'assignedTo')}</th>
                    <th className="text-left px-3 py-2">{t(lang, 'assignedBy')}</th>
                    <th className="text-left px-3 py-2">{t(lang, 'departments')}</th>
                    <th className="text-left px-3 py-2">{t(lang, 'dueDate')}</th>
                    <th className="text-left px-3 py-2">{t(lang, 'status')}</th>
                    <th className="text-right px-3 py-2">{t(lang, 'completion')}</th>
                    <th className="text-left px-3 py-2">{t(lang, 'priority')}</th>
                    <th className="text-left px-3 py-2">{t(lang, 'frequency')}</th>
                    <th className="text-left px-3 py-2">{t(lang, 'mandatory')}</th>
                  </tr>
                </thead>
                <tbody>
                  {(taskReport as any[]).map((row: any, i: number) => (
                    <tr key={i} className="border-t">
                      <td className="px-3 py-1.5 font-medium">{row.task}</td>
                      <td className="px-3 py-1.5">{row.assigned_to}</td>
                      <td className="px-3 py-1.5">{row.assigned_by || '—'}</td>
                      <td className="px-3 py-1.5">{row.department || '—'}</td>
                      <td className="px-3 py-1.5">{row.due_date || '—'}</td>
                      <td className="px-3 py-1.5">{row.status}</td>
                      <td className="px-3 py-1.5 text-right">{row.completion_pct}%</td>
                      <td className="px-3 py-1.5"><span className={`px-1.5 py-0.5 rounded ${priorityStyle(row.priority)}`}>{row.priority}</span></td>
                      <td className="px-3 py-1.5">{row.frequency}</td>
                      <td className="px-3 py-1.5">{row.mandatory ? t(lang, 'yes') : t(lang, 'no')}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              {(taskReport as any[]).length === 0 && <p className="text-center text-gray-400 py-6 text-sm">No task report rows for this period.</p>}
            </div>
          </div>

          </div>
          )}

          {reportsSubTab === 'performance' && (
        <div className="space-y-4">
          <div className="bg-blue-50 border border-blue-100 rounded-xl p-3 text-xs text-blue-950 space-y-1">
            <p className="font-semibold text-blue-900">How the performance % is calculated</p>
            <p><b>Responsibilities only.</b> Each row is Weightage % × Verified Achieved % = Contribution. Approved N/A is left out. Rejected N/A counts as a miss. A verified Missed uses the Achieved % entered on approval.</p>
            <p>Tasks are on the Tasks Performance tab. The combined appraisal is on the Appraisal tab.</p>
          </div>
          <div className="space-y-3">
            {(perfData as any[]).map((p: any, i: number) => (
              <div key={i} className="bg-white rounded-xl border p-4">
                <div className="flex items-start justify-between mb-2">
                  <div>
                    <p className="font-semibold text-gray-800">{p.employee_name}</p>
                    <p className="text-xs text-gray-500">{p.department_name}</p>
                    <div className="flex gap-3 text-xs mt-1 flex-wrap">
                      <span className="text-green-600">✅ Done: {p.done_tasks}</span>
                      <span className="text-red-500">❌ Missed: {p.missed_tasks}</span>
                      <span className="text-purple-600">🔴 Blocked: {p.blocked_tasks}</span>
                      {Array.isArray(p.responsibility_lines) && p.responsibility_lines.length > 0 && (
                        <table className="mt-2 w-full text-[11px] border">
                          <thead className="bg-gray-50 text-gray-500">
                            <tr>
                              <th className="text-left px-2 py-1">Responsibility</th>
                              <th className="text-right px-2 py-1">Weightage %</th>
                              <th className="text-right px-2 py-1">Verified Achieved %</th>
                              <th className="text-right px-2 py-1">Contribution</th>
                            </tr>
                          </thead>
                          <tbody>
                            {p.responsibility_lines.map((line: any) => (
                              <tr key={line.responsibility_id} className="border-t">
                                <td className="px-2 py-1">{line.title}</td>
                                <td className="px-2 py-1 text-right">{line.weightage_pct}</td>
                                <td className="px-2 py-1 text-right">{line.verified_achieved_pct}</td>
                                <td className="px-2 py-1 text-right">{line.contribution_pct}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      )}
                      {p.issues_total > 0 && <span className="text-amber-600">⚠️ Issues: {p.issues_total} ({p.issues_major} major)</span>}
                      {p.blockers_caused > 0 && <span className="text-purple-700">🔴 Caused blocks: {p.blockers_caused}</span>}
                    </div>
                  </div>
                  <div className="text-right">
                    <p className={`text-2xl font-bold ${(p.responsibility_performance_pct ?? 0) >= 80 ? 'text-green-600' : (p.responsibility_performance_pct ?? 0) >= 50 ? 'text-amber-600' : 'text-red-600'}`}>{p.responsibility_performance_pct ?? 0}%</p>
                    <p className="text-[10px] text-gray-400">Responsibilities</p>
                    <button onClick={() => { setAppraisalEmp(p.employee_id); setReportsEmp(p.employee_id); setReportsSubTab('appraisal') }} className="text-xs text-blue-600 underline">Appraisal</button>
                  </div>
                </div>
                <div className="h-2 bg-gray-100 rounded-full overflow-hidden">
                  <div className={`h-full rounded-full ${(p.responsibility_performance_pct ?? 0) >= 80 ? 'bg-green-500' : (p.responsibility_performance_pct ?? 0) >= 50 ? 'bg-amber-400' : 'bg-red-500'}`} style={{ width: `${p.responsibility_performance_pct ?? 0}%` }} />
                </div>
              </div>
            ))}
            {(perfData as any[]).length === 0 && <p className="text-center text-gray-400 py-8 text-sm">No data yet. Mark tasks in HOD view first.</p>}
          </div>
        </div>
          )}
        </div>
      )}

      {/* ── COMPLETE TASK MODAL ── */}
      {completeModal && (
        <div className="fixed inset-0 bg-black/40 z-50 flex items-center justify-center p-4">
          <div className="bg-white rounded-2xl shadow-2xl w-full max-w-md p-6 space-y-4">
            <h3 className="font-semibold text-amber-700">✓ Complete task</h3>
            <p className="text-sm text-gray-600">{completeModal.title}</p>
            <div>
              <label className="text-xs text-gray-500">Status *</label>
              <select value={completeOutcome} onChange={e => setCompleteOutcome(e.target.value)} className="w-full border rounded px-2 py-1.5 text-sm mt-1">
                {TASK_LOG_STATUSES.map(st => <option key={st}>{st}</option>)}
              </select>
            </div>
            {completeOutcome === 'Blocked' && (
              <div>
                <label className="text-xs text-gray-500">Blocker employee *</label>
                <select value={completeBlocker} onChange={e => setCompleteBlocker(e.target.value)} className="w-full border rounded px-2 py-1.5 text-sm mt-1">
                  <option value="">Select</option>
                  {(blockerChoices as any[]).map((e: any) => <option key={e.id} value={e.id}>{e.name}</option>)}
                </select>
              </div>
            )}
            <div>
              <label className="text-xs text-gray-500">{completeOutcome === 'Missed' || completeOutcome === 'Blocked' ? 'Reason *' : 'Notes (optional)'}</label>
              <textarea value={completeNotes} onChange={e => setCompleteNotes(e.target.value)} rows={3}
                className="w-full border rounded px-2 py-1.5 text-sm mt-1" placeholder="What was done?" />
            </div>
            <div className="flex gap-2">
              <button onClick={() => {
                if ((completeOutcome === 'Missed' || completeOutcome === 'Blocked') && !completeNotes.trim()) { alert('A reason is required'); return }
                if (completeOutcome === 'Blocked' && !completeBlocker) { alert('Select the blocker employee'); return }
                completeOneTimeTaskMut.mutate({
                  id: completeModal.id, notes: completeNotes, title: completeModal.title,
                  outcome: completeOutcome, blocker_employee_id: completeBlocker ? +completeBlocker : undefined,
                })
              }}
                disabled={completeOneTimeTaskMut.isPending}
                className="flex-1 py-2 bg-amber-500 text-white rounded-lg text-sm disabled:opacity-50">
                {completeOneTimeTaskMut.isPending ? 'Saving…' : 'Submit for approval'}
              </button>
              <button onClick={() => setCompleteModal(null)} className="px-4 border rounded-lg text-sm">Cancel</button>
            </div>
          </div>
        </div>
      )}

      {breakPrompt && (
        <BreakConfirmModal
          title={breakPrompt.title}
          breaks={breakPrompt.breaks}
          busy={endRespMut.isPending || completeOneTimeTaskMut.isPending}
          onCancel={() => setBreakPrompt(null)}
          onDecide={decision => {
            if (breakPrompt.kind === 'resp') {
              endRespMut.mutate({ id: breakPrompt.id, log_date: breakPrompt.log_date, title: breakPrompt.title, break_decision: decision })
            } else {
              completeOneTimeTaskMut.mutate({ id: breakPrompt.id, notes: breakPrompt.notes, title: breakPrompt.title, break_decision: decision, outcome: breakPrompt.outcome, blocker_employee_id: breakPrompt.blocker_employee_id })
            }
          }}
        />
      )}
      {holdTask && <HoldModal task={holdTask} onClose={() => setHoldTask(null)} onSaved={invalidateTaskMetrics} />}
      {showHolidays && <HolidayModal onClose={() => setShowHolidays(false)} />}

      {/* ── APPROVAL MODAL ── */}
      {approvalModal && (
        <div className="fixed inset-0 bg-black/40 z-50 flex items-center justify-center p-4">
          <div className="bg-white rounded-2xl shadow-2xl w-full max-w-md p-6 space-y-4">
            <h3 className={`font-semibold ${approvalModal.action === 'approve' ? 'text-green-700' : 'text-red-700'}`}>
              {approvalModal.action === 'approve' ? '✅ Approve task' : '↩ Reject task'}
            </h3>
            <p className="text-sm text-gray-600">{approvalModal.title}</p>
            {approvalModal.action === 'approve' && (
              <div>
                <label className="text-xs text-gray-500">Achieved % (0–100) *</label>
                <input type="number" min={0} max={100} value={approvalPct} onChange={e => setApprovalPct(e.target.value)}
                  className="w-full border rounded px-2 py-1.5 text-sm mt-1" placeholder="How much of this task was achieved?" />
              </div>
            )}
            <div>
              <label className="text-xs text-gray-500">{approvalModal.action === 'approve' ? 'Notes (optional)' : 'Rejection reason *'}</label>
              <textarea value={approvalNotes} onChange={e => setApprovalNotes(e.target.value)} rows={3}
                className="w-full border rounded px-2 py-1.5 text-sm mt-1"
                placeholder={approvalModal.action === 'approve' ? '' : 'Why is this being rejected?'} />
            </div>
            <div className="flex gap-2">
              <button
                onClick={() => {
                  if (approvalModal.action === 'approve') {
                    const n = achievedPctOrNull(approvalPct)
                    if (n == null) return
                    approveOneTimeTaskMut.mutate({ id: approvalModal.id, notes: approvalNotes, achievement_pct: n })
                  } else {
                    if (!approvalNotes.trim()) { alert('Enter a rejection reason'); return }
                    rejectOneTimeTaskMut.mutate({ id: approvalModal.id, notes: approvalNotes.trim() })
                  }
                }}
                disabled={approveOneTimeTaskMut.isPending || rejectOneTimeTaskMut.isPending}
                className={`flex-1 py-2 text-white rounded-lg text-sm disabled:opacity-50 ${approvalModal.action === 'approve' ? 'bg-green-600' : 'bg-red-500'}`}>
                {approvalModal.action === 'approve' ? 'Approve & close' : 'Reject — send back'}
              </button>
              <button onClick={() => setApprovalModal(null)} className="px-4 border rounded-lg text-sm">Cancel</button>
            </div>
          </div>
        </div>
      )}

      {/* ── REASSIGN MODAL ── */}
      {reassignTaskModal && (
        <div className="fixed inset-0 bg-black/40 z-50 flex items-center justify-center p-4">
          <div className="bg-white rounded-2xl shadow-2xl w-full max-w-lg p-6 space-y-3 text-sm">
            <h4 className="font-semibold text-amber-900">
              Reassign: {reassignTaskModal.title}
            </h4>
            <p className="text-xs text-amber-800">Temporary clone(s) under Additional Work — uses the backup person. Original recurring assignment unchanged outside the date range.</p>
            <div className="grid md:grid-cols-2 gap-2">
              <div>
                <label className="text-xs text-gray-600">Date from</label>
                <input type="date" value={reassignForm.date_from} onChange={e => setReassignForm(f => ({ ...f, date_from: e.target.value, reassignment_date: e.target.value }))} className="w-full border rounded px-2 py-1.5 text-sm mt-0.5" />
              </div>
              <div>
                <label className="text-xs text-gray-600">Date to</label>
                <input type="date" value={reassignForm.date_to} onChange={e => setReassignForm(f => ({ ...f, date_to: e.target.value }))} className="w-full border rounded px-2 py-1.5 text-sm mt-0.5" />
              </div>
            </div>
            <div className="flex gap-2 pt-1">
              <button
                type="button"
                disabled={!reassignForm.original_responsibility_id || !reassignForm.date_from || !reassignForm.date_to || reassignMut.isPending}
                onClick={() => reassignMut.mutate({
                  original_responsibility_id: +reassignForm.original_responsibility_id,
                  date_from: reassignForm.date_from,
                  date_to: reassignForm.date_to,
                  reassignment_date: reassignForm.date_from,
                })}
                className="px-3 py-1.5 bg-amber-800 text-white rounded-lg text-xs disabled:opacity-50"
              >
                Save
              </button>
              <button type="button" onClick={() => setReassignTaskModal(null)} className="px-3 py-1.5 border rounded-lg text-xs">Cancel</button>
            </div>
          </div>
        </div>
      )}

      {/* ── BLOCKED MODAL ── */}
      {blockedModal && (
        <div className="fixed inset-0 bg-black/40 z-50 flex items-center justify-center p-4">
          <div className="bg-white rounded-2xl shadow-2xl w-full max-w-md p-6 space-y-4">
            <h3 className="font-semibold text-purple-700">🔴 Task blocked — who is responsible?</h3>
            <p className="text-xs text-gray-500 bg-purple-50 px-3 py-2 rounded-lg">
              This task is blocked. An issue will be added automatically to the blocker employee&apos;s record.
            </p>
            <div className="space-y-3">
              <div><label className="text-xs text-gray-500">Blocker Employee *</label>
                <select value={blockedForm.blocker_employee_id} onChange={e => setBlockedForm(f => ({ ...f, blocker_employee_id: e.target.value }))}
                  className="w-full border rounded px-2 py-1.5 text-sm mt-1">
                  <option value="">Select employee</option>
                  {blockerChoices.map((e: any) => <option key={e.id} value={e.id}>{e.name} ({e.department_name || '—'})</option>)}
                </select>
              </div>
              <div><label className="text-xs text-gray-500">Reason *</label>
                <input value={blockedForm.blocker_reason} onChange={e => setBlockedForm(f => ({ ...f, blocker_reason: e.target.value }))}
                  placeholder="e.g. Cutting data not provided"
                  className="w-full border rounded px-2 py-1.5 text-sm mt-1" /></div>
            </div>
            <div className="flex gap-2">
              <button onClick={() => markTaskMut.mutate({
                responsibility_id: blockedModal.respId,
                log_date: blockedModal.date,
                status: 'Blocked',
                marked_by: blockedForm.marked_by,
                blocker_employee_id: blockedForm.blocker_employee_id ? +blockedForm.blocker_employee_id : null,
                blocker_reason: blockedForm.blocker_reason,
              })}
                disabled={markTaskMut.isPending || !blockedForm.blocker_employee_id || !blockedForm.blocker_reason}
                className="flex-1 py-2 bg-purple-600 text-white rounded-lg text-sm disabled:opacity-50">
                {markTaskMut.isPending ? 'Saving…' : '🔴 Mark Blocked + Auto Issue'}
              </button>
              <button onClick={() => setBlockedModal(null)} className="px-4 border rounded-lg text-sm">Cancel</button>
            </div>
          </div>
        </div>
      )}

      {Array.isArray(myPendingFaults) && myPendingFaults.length > 0 && (() => {
        const fault = myPendingFaults[0]
        return (
          <div className="fixed inset-0 bg-black/50 z-[60] flex items-center justify-center p-4">
            <div className="bg-white rounded-2xl shadow-2xl w-full max-w-md p-6 space-y-3">
              <h3 className="font-semibold text-red-700">Fault recorded for you</h3>
              <p className="text-sm"><b>Fault:</b> {fault.title}</p>
              <p className="text-xs text-gray-600"><b>Type:</b> {fault.issue_type || '—'} · <b>Severity:</b> {fault.severity || '—'}</p>
              <p className="text-xs text-gray-600"><b>Recorded by:</b> {fault.recorded_by || '—'}</p>
              {fault.description && <p className="text-xs text-gray-600">{fault.description}</p>}
              <button type="button" className="text-xs text-indigo-700 underline" onClick={() => openIssueHistory(fault.id)}>View History</button>
              {showHistoryId === fault.id && (
                <ul className="text-[11px] max-h-32 overflow-auto border rounded p-2">
                  {issueHistory.map((h: any) => <li key={h.id}>{h.created_at} · {h.action} · {h.new_value}</li>)}
                </ul>
              )}
              <textarea value={faultReply} onChange={e => setFaultReply(e.target.value)} rows={2} placeholder="Reason or reply (optional to accept, required to dispute)" className="w-full border rounded px-2 py-1 text-sm" />
              <div className="flex gap-2">
                <button type="button" className="flex-1 py-2 bg-green-700 text-white rounded text-sm" onClick={() => {
                  api.post(`/hrm/issues/${fault.id}/accept`, { resolution: faultReply }).then(() => { setFaultReply(''); invalidateIssues() }).catch((e: any) => alert(e?.response?.data?.detail || 'Could not accept'))
                }}>Yes — Accept Fault</button>
                <button type="button" className="flex-1 py-2 bg-amber-600 text-white rounded text-sm" onClick={() => {
                  if (!faultReply.trim()) { alert('Enter your reply to dispute'); return }
                  api.post(`/hrm/issues/${fault.id}/dispute`, { resolution: faultReply.trim() }).then(() => { setFaultReply(''); invalidateIssues() }).catch((e: any) => alert(e?.response?.data?.detail || 'Could not dispute'))
                }}>No — Dispute Fault</button>
              </div>
            </div>
          </div>
        )
      })()}
    </div>
  )
}
