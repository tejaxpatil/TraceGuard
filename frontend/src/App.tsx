import { Fragment, useCallback, useEffect, useMemo, useState, type FormEvent } from 'react'
import {
  Activity, AlertTriangle,
  Bell, CheckCircle2, CheckCheck, ChevronDown, CircleDot,
  LayoutDashboard, RefreshCw, Search,
  Server, ShieldCheck, Zap, X, Plus, Pencil, Trash2, Settings2,
  BrainCircuit, GitCompareArrows, Clock3, Database, CircleX, GitBranch, Layers, Filter,
} from 'lucide-react'

import {
  Area, AreaChart, CartesianGrid, ResponsiveContainer,
  Tooltip, XAxis, YAxis, LineChart, Line, Legend,
} from 'recharts'

const API = (import.meta.env.VITE_API_BASE_URL ?? '').replace(/\/$/, '')
const PROMETHEUS_ENABLED = import.meta.env.VITE_ENABLE_PROMETHEUS !== 'false'

type IntelligenceResult = {
  timestamp?: string
  service_name?: string
  is_anomaly?: boolean
  anomaly_status?: string
  anomaly_score?: number
  predicted_scenario?: string
  classification_confidence?: number
  confidence_level?: string
  assessment?: string
  interpretation?: string
}


type TelemetryEvent = {
  timestamp: string
  service_name: string
  host: string
  cpu_percent: number
  memory_percent: number
  latency_ms: number
  error_rate: number
  request_rate: number
  status: 'healthy' | 'degraded' | 'down'
}

type TelemetryResponse = {
  count: number
  total: number
  limit: number
  offset: number
  events: TelemetryEvent[]
}


type AlertRule = {
  id: number
  name: string
  metric: string
  operator: string
  threshold: number
  service_name: string | null
  predicted_scenario: string | null
  cooldown_seconds: number
  enabled: boolean
  created_at: string
  updated_at: string
  last_triggered_at: string | null
}

type AlertIncident = {
  id: number
  rule_id: number | null
  rule_name: string
  service_name: string
  metric: string
  operator: string
  threshold: number
  latest_observed_value: number
  predicted_scenario: string | null
  status: 'open' | 'acknowledged' | 'resolved'
  severity: 'warning' | 'high' | 'critical'
  event_count: number
  summary: string
  first_seen: string
  last_seen: string
  acknowledged_at: string | null
  resolved_at: string | null
}

type AlertEvent = {
  id: number
  incident_id: number | null
  rule_id: number
  rule_name: string
  service_name: string
  metric: string
  observed_value: number
  operator: string
  threshold: number
  predicted_scenario: string | null
  message: string
  created_at: string
}

type AlertNotification = {
  id: number
  event_id: number
  incident_id: number | null
  rule_id: number | null
  title: string
  message: string
  severity: 'warning' | 'high' | 'critical'
  service_name: string
  predicted_scenario: string | null
  created_at: string
  read_at: string | null
}

type IncidentEvidenceSnapshot = {
  telemetry: {
    timestamp?: string
    host?: string
    cpu_percent?: number
    memory_percent?: number
    latency_ms?: number
    error_rate?: number
    request_rate?: number
    status?: string
  } | null
  intelligence: {
    assessment?: string
    is_anomaly?: boolean
    anomaly_status?: string
    anomaly_score?: number
    predicted_scenario?: string
    classification_confidence?: number
    confidence_level?: string
    interpretation?: string
  } | null
}

type IncidentDetailEvent = AlertEvent & { evidence: IncidentEvidenceSnapshot | null }

type IncidentDetail = {
  incident: AlertIncident
  events: IncidentDetailEvent[]
  total_events: number
  evidence_available_count: number
}


type ShadowStatus = {
  enabled: boolean
  ready: boolean
  message?: string
  error?: string
  classifier_artifact?: string
  anomaly_artifact?: string
  anomaly_threshold?: number
  production_decisions_modified?: boolean
}

type ShadowStats = {
  total_records: number
  successful: number
  failed: number
  average_duration_ms: number | null
  last_success_at: string | null
}

type ShadowInferenceRecord = {
  id: number
  status: 'success' | 'error'
  telemetry: {
    timestamp?: string
    service_name?: string
    host?: string
    status?: string
    cpu_percent?: number
    memory_percent?: number
    latency_ms?: number
    error_rate?: number
    request_rate?: number
  }
  production: {
    predicted_scenario?: string | null
    is_anomaly?: boolean | null
    anomaly_score?: number | null
  }
  shadow: {
    model_family?: string
    classifier_artifact?: string
    anomaly_artifact?: string
    predicted_scenario?: string
    classification_confidence?: number
    top_predictions?: Array<{ scenario: string; probability: number }>
    is_anomaly?: boolean
    anomaly_score?: number
    anomaly_threshold?: number
    timings_ms?: { classifier?: number; anomaly?: number; total?: number; service_total?: number }
  }
  timings_ms?: { classifier?: number; anomaly?: number; total?: number; service_total?: number }
  error?: string | null
  created_at?: string
}


type SnapshotShadowStatus = {
  enabled: boolean
  ready: boolean
  classifier_artifact?: string
  minimum_services?: number
  maximum_services?: number
  maximum_timestamp_skew_seconds?: number
  request_event_limit?: number
  buffering_mode?: string
  idempotency?: string
  production_decisions_modified?: boolean
  message?: string
  error?: string
}

type SnapshotShadowStats = {
  total_snapshots: number
  successful: number
  rejected: number
  failed: number
  average_duration_ms: number | null
  last_success_at: string | null
  retention_limit: number
}

type SnapshotShadowPrediction = {
  service_name: string
  timestamp?: string
  predicted_scenario: string
  confidence: number
  top_predictions?: Array<{ scenario: string; probability: number }>
}

type SnapshotShadowRecord = {
  id?: number
  status: 'success' | 'rejected' | 'error'
  snapshot_id: string
  service_count: number
  missing_services: string[]
  timestamp_span_seconds?: number
  duration_ms: number
  inference?: {
    model_family?: string
    classifier_artifact?: string
    predictions: SnapshotShadowPrediction[]
    service_count?: number
    missing_services?: string[]
    timestamp_span_seconds?: number
    duration_ms?: number
  }
  reason?: string
  error?: string
  created_at?: string
  idempotent_replay?: boolean
}

type SnapshotMonitorStatus = {
  enabled: boolean
  mode: string
  slow_snapshot_threshold_ms: number
  low_confidence_threshold: number
  non_normal_prediction_is_confirmed_incident: boolean
  production_alerts_modified: boolean
  retention_limit: number
}

type SnapshotMonitorStats = {
  total_findings: number
  open: number
  acknowledged: number
  resolved: number
  by_severity: { critical: number; warning: number; info: number }
  active_by_type: Array<{ alert_type: string; count: number }>
  retention_limit: number
  production_alerts_modified: boolean
}

type SnapshotMonitorFinding = {
  id: number
  snapshot_id: string
  snapshot_result_id: number | null
  created_at: string
  updated_at: string
  alert_type: string
  severity: 'critical' | 'warning' | 'info'
  service_name: string | null
  scenario: string | null
  confidence: number | null
  message: string
  status: 'open' | 'acknowledged' | 'resolved'
  details: Record<string, unknown>
}

type SnapshotMonitorEpisode = {
  id: number
  title: string
  family: string
  scope: string
  severity: 'critical' | 'warning' | 'info'
  service_name: string | null
  scenario: string | null
  status: 'open' | 'acknowledged' | 'resolved'
  first_seen: string
  last_seen: string
  first_snapshot_id: string
  last_snapshot_id: string
  occurrence_count: number
  suppressed_count: number
  distinct_snapshots: number
  last_message: string
}

type SnapshotMonitorEpisodeStats = {
  total_episodes: number
  open: number
  acknowledged: number
  resolved: number
  grouped_findings: number
  suppressed_findings: number
  noise_reduction_percent: number
  active_by_severity: { critical?: number; warning?: number; info?: number }
  correlation_window_seconds: number
  mode: string
  production_alerts_modified: boolean
}

const ALERT_METRICS = [
  { value: 'cpu_percent', label: 'CPU utilization (%)' },
  { value: 'memory_percent', label: 'Memory utilization (%)' },
  { value: 'latency_ms', label: 'Latency (ms)' },
  { value: 'error_rate_percent', label: 'Error rate (%)' },
  { value: 'request_rate', label: 'Request rate (requests/sec)' },
  { value: 'anomaly_score', label: 'Isolation Forest anomaly score' },
  { value: 'classification_confidence_percent', label: 'Classification confidence (%)' },
]

const ALERT_SCENARIOS = [
  { value: 'normal', label: 'Normal' },
  { value: 'database_saturation', label: 'Database saturation' },
  { value: 'database_failure', label: 'Database failure' },
  { value: 'payment_latency', label: 'Payment latency' },
  { value: 'auth_cpu_spike', label: 'Auth CPU spike' },
  { value: 'network_degradation', label: 'Network degradation' },
]


type ApiState = {
  health: {
    status?: string
    storage?: {
      telemetry_records?: number
      intelligence_records?: number
    }
  } | null
  stats: { total?: number } | null
  results: IntelligenceResult[]
  telemetry: { total?: number } | null
  error: string
  loading: boolean
}

const initialState: ApiState = {
  health: null,
  stats: null,
  results: [],
  telemetry: null,
  error: '',
  loading: true,
}

const NAVIGATION_ITEMS = [
  { id: 'overview', label: 'Overview', icon: LayoutDashboard },
  { id: 'telemetry', label: 'Telemetry', icon: Activity },
  { id: 'anomalies', label: 'Anomalies', icon: AlertTriangle },
  { id: 'intelligence', label: 'AI Intelligence', icon: Zap },
  { id: 'shadow', label: 'Shadow Models', icon: GitCompareArrows },
  { id: 'snapshot-monitor', label: 'Snapshot Monitor', icon: Database },
  { id: 'alert-rules', label: 'Alert Rules', icon: Settings2 },
]


async function getJSON(path: string) {
  const response = await fetch(`${API}${path}`)
  if (!response.ok) throw new Error(`${path}: HTTP ${response.status}`)
  return response.json()
}

function formatNumber(value: unknown) {
  return typeof value === 'number' ? value.toLocaleString() : '—'
}

function formatTime(value?: string) {
  if (!value) return '—'
  const date = new Date(value)
  return Number.isNaN(date.getTime())
    ? value
    : date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
}



type PrometheusSample = {
  metric: Record<string, string>
  value: [number, string]
}

type PrometheusResponse = {
  status: string
  data: {
    result: PrometheusSample[]
  }
}

type ServiceMetric = {
  name: string
  up: boolean
  requests: number
  errors: number
}

type TrafficPoint = {
  [key: string]: number | string
  timestamp: number
  time: string
  'auth-service': number
  'payment-service': number
  'database-service': number
  'order-service': number
  'auth-p95': number
  'payment-p95': number
  'database-p95': number
  'order-p95': number
  successful: number
  failed: number
}

async function queryPrometheus(query: string): Promise<PrometheusSample[]> {
  const response = await fetch(
    `/prometheus/api/v1/query?query=${encodeURIComponent(query)}`
  )

  if (!response.ok) {
    throw new Error(`Prometheus returned HTTP ${response.status}`)
  }

  const json: PrometheusResponse = await response.json()

  if (json.status !== 'success') {
    throw new Error('Prometheus query failed')
  }

  return json.data.result
}



type PrometheusMatrixSample = {
  metric: Record<string, string>
  values: [number, string][]
}

type PrometheusRangeResponse = {
  status: string
  data: {
    resultType: string
    result: PrometheusMatrixSample[]
  }
}

async function queryPrometheusRange(
  query: string,
  start: number,
  end: number,
  step: number
): Promise<PrometheusMatrixSample[]> {
  const params = new URLSearchParams({
    query,
    start: String(start),
    end: String(end),
    step: String(step),
  })

  const response = await fetch(
    `/prometheus/api/v1/query_range?${params.toString()}`
  )

  if (!response.ok) {
    throw new Error(`Prometheus returned HTTP ${response.status}`)
  }

  const json: PrometheusRangeResponse = await response.json()

  if (json.status !== 'success') {
    throw new Error('Prometheus range query failed')
  }

  return json.data.result
}




function App() {
  const [data, setData] = useState(initialState)
  const [lastUpdated, setLastUpdated] = useState<Date | null>(null)
  const [search, setSearch] = useState('')
  const [assessmentFilter, setAssessmentFilter] = useState<'all' | 'anomaly' | 'normal' >('all')
  const [assessmentServiceFilter, setAssessmentServiceFilter] = useState('all')
  const [assessmentScenarioFilter, setAssessmentScenarioFilter] = useState('all')
  const [assessmentPage, setAssessmentPage] = useState(0)

  const [assessmentResults, setAssessmentResults] = useState<IntelligenceResult[]>([])
  const [assessmentTotal, setAssessmentTotal] = useState(0)
  const [assessmentLoading, setAssessmentLoading] = useState(false)
  const [assessmentError, setAssessmentError] = useState('')

  const [expandedAssessment, setExpandedAssessment] = useState<string | null>(null)
  const [serviceMetrics, setServiceMetrics] = useState<ServiceMetric[]>([])
  const [serviceMetricsError, setServiceMetricsError] = useState('')
  const [trafficRange, setTrafficRange] = useState('15m')
  const [trafficData, setTrafficData] = useState<TrafficPoint[]>([])
  const [trafficError, setTrafficError] = useState('')
  const [latencyData, setLatencyData] = useState<TrafficPoint[]>([])
  const [activeSection, setActiveSection] = useState('overview')
  const [alertsOpen, setAlertsOpen] = useState(false)
  const [notifications, setNotifications] = useState<AlertNotification[]>([])
  const [notificationUnreadCount, setNotificationUnreadCount] = useState(0)
  const [notificationTotal, setNotificationTotal] = useState(0)
  const [notificationLoading, setNotificationLoading] = useState(false)
  const [notificationError, setNotificationError] = useState('')
  const [alertRules, setAlertRules] = useState<AlertRule[]>([])
  const [alertEvents, setAlertEvents] = useState<AlertEvent[]>([])
  const [alertEventsTotal, setAlertEventsTotal] = useState(0)
  const [alertIncidents, setAlertIncidents] = useState<AlertIncident[]>([])
  const [alertIncidentsTotal, setAlertIncidentsTotal] = useState(0)
  const [selectedIncidentDetail, setSelectedIncidentDetail] = useState<IncidentDetail | null>(null)
  const [incidentDetailLoading, setIncidentDetailLoading] = useState(false)
  const [incidentDetailError, setIncidentDetailError] = useState('')
  const [alertEventsPage, setAlertEventsPage] = useState(0)
  const [alertRulesLoading, setAlertRulesLoading] = useState(false)
  const [alertRulesError, setAlertRulesError] = useState('')
  const [alertRuleNotice, setAlertRuleNotice] = useState('')
  const [alertFormOpen, setAlertFormOpen] = useState(false)
  const [editingAlertRuleId, setEditingAlertRuleId] = useState<number | null>(null)
  const [alertRuleSaving, setAlertRuleSaving] = useState(false)
  const [alertRuleForm, setAlertRuleForm] = useState({
    name: '',
    metric: 'cpu_percent',
    operator: '>',
    threshold: '80',
    service_name: 'all',
    predicted_scenario: 'all',
    cooldown_seconds: '300',
  })

  const [telemetryEvents, setTelemetryEvents] = useState<TelemetryEvent[]>([])
  const [telemetryTotal, setTelemetryTotal] = useState(0)
  const [telemetryServiceFilter, setTelemetryServiceFilter] = useState('all')
  const [telemetryStatusFilter, setTelemetryStatusFilter] = useState('all')
  const [telemetryPage, setTelemetryPage] = useState(0)
  const [telemetryLoading, setTelemetryLoading] = useState(false)
  const [telemetryExplorerError, setTelemetryExplorerError] = useState('')
  const [expandedTelemetry, setExpandedTelemetry] = useState<string | null>(null)

  const [shadowStatus, setShadowStatus] = useState<ShadowStatus | null>(null)
  const [shadowStats, setShadowStats] = useState<ShadowStats | null>(null)
  const [shadowResults, setShadowResults] = useState<ShadowInferenceRecord[]>([])
  const [shadowTotal, setShadowTotal] = useState(0)
  const [shadowLoading, setShadowLoading] = useState(true)
  const [shadowError, setShadowError] = useState('')
  const [shadowServiceFilter, setShadowServiceFilter] = useState('all')
  const [shadowOutcomeFilter, setShadowOutcomeFilter] = useState<'all' | 'success' | 'error'>('all')
  const [shadowAnomalyOnly, setShadowAnomalyOnly] = useState(false)
  const [shadowRefreshToken, setShadowRefreshToken] = useState(0)

  const [snapshotStatus, setSnapshotStatus] = useState<SnapshotShadowStatus | null>(null)
  const [snapshotStats, setSnapshotStats] = useState<SnapshotShadowStats | null>(null)
  const [snapshotResults, setSnapshotResults] = useState<SnapshotShadowRecord[]>([])
  const [snapshotTotal, setSnapshotTotal] = useState(0)
  const [snapshotLoading, setSnapshotLoading] = useState(true)
  const [snapshotError, setSnapshotError] = useState('')
  const [snapshotOutcomeFilter, setSnapshotOutcomeFilter] = useState<'all' | 'success' | 'rejected' | 'error'>('all')
  const [snapshotRefreshToken, setSnapshotRefreshToken] = useState(0)
  const [expandedSnapshotId, setExpandedSnapshotId] = useState<string | null>(null)

  const [snapshotMonitorStatus, setSnapshotMonitorStatus] = useState<SnapshotMonitorStatus | null>(null)
  const [snapshotMonitorStats, setSnapshotMonitorStats] = useState<SnapshotMonitorStats | null>(null)
  const [snapshotMonitorFindings, setSnapshotMonitorFindings] = useState<SnapshotMonitorFinding[]>([])
  const [snapshotMonitorTotal, setSnapshotMonitorTotal] = useState(0)
  const [snapshotMonitorLoading, setSnapshotMonitorLoading] = useState(true)
  const [snapshotMonitorError, setSnapshotMonitorError] = useState('')
  const [snapshotMonitorStatusFilter, setSnapshotMonitorStatusFilter] = useState<'all' | 'open' | 'acknowledged' | 'resolved'>('all')
  const [snapshotMonitorSeverityFilter, setSnapshotMonitorSeverityFilter] = useState<'all' | 'critical' | 'warning' | 'info'>('all')
  const [snapshotMonitorRefreshToken, setSnapshotMonitorRefreshToken] = useState(0)
  const [snapshotMonitorActionId, setSnapshotMonitorActionId] = useState<number | null>(null)
  const [snapshotMonitorNotice, setSnapshotMonitorNotice] = useState('')
  const [snapshotMonitorEpisodes, setSnapshotMonitorEpisodes] = useState<SnapshotMonitorEpisode[]>([])
  const [snapshotMonitorEpisodeStats, setSnapshotMonitorEpisodeStats] = useState<SnapshotMonitorEpisodeStats | null>(null)
  const [snapshotMonitorEpisodeActionId, setSnapshotMonitorEpisodeActionId] = useState<number | null>(null)


  // const loadDashboard = useCallback(async () => {
  //   try {
      
  //   const [
  //     health,
  //     stats,
  //     results,
  //     telemetry,
  //     availability,
  //     requests,
  //     serverErrors,
  //   ] = await Promise.all([
  //     getJSON('/health'),
  //     getJSON('/api/v1/intelligence/stats'),
  //     getJSON('/api/v1/intelligence/results?limit=100'),
  //     getJSON('/api/v1/telemetry?limit=100'),

  //     queryPrometheus('up'),

  //     queryPrometheus(
  //       'sum by (service) (traceguard_http_requests_total)'
  //     ),

  //     queryPrometheus(
  //       'sum by (service) (traceguard_http_requests_total{status_code=~"5.."})'
  //     ),
  //   ])

  //   const serviceNames = [
  //     'auth-service',
  //     'payment-service',
  //     'database-service',
  //     'order-service',
  //   ]

  //   const jobNames: Record<string, string> = {
  //     'traceguard-auth': 'auth-service',
  //     'traceguard-payment': 'payment-service',
  //     'traceguard-database': 'database-service',
  //     'traceguard-order': 'order-service',
  //   }

  //   const metrics = serviceNames.map((name) => {
  //     const availabilityMetric = availability.find(
  //       (item) => jobNames[item.metric.job] === name
  //     )

  //     const requestMetric = requests.find(
  //       (item) => item.metric.service === name
  //     )

  //     const errorMetric = serverErrors.find(
  //       (item) => item.metric.service === name
  //     )

  //     return {
  //       name,
  //       up: availabilityMetric?.value[1] === '1',
  //       requests: Number(requestMetric?.value[1] ?? 0),
  //       errors: Number(errorMetric?.value[1] ?? 0),
  //     }
  //   })

  //   setServiceMetrics(metrics)


  //     setData({
  //       health,
  //       stats,
  //       results: results.results ?? [],
  //       telemetry,
  //       error: '',
  //       loading: false,
  //     })

  //     setLastUpdated(new Date())
  //   } catch (error) {
  //     setData((previous) => ({
  //       ...previous,
  //       loading: false,
  //       error: error instanceof Error ? error.message : 'Unable to reach the backend',
  //     }))
  //   }
  // }, [])


const loadDashboard = useCallback(async () => {
  try {
    // Core FastAPI requests must succeed independently of Prometheus.
    const [health, stats, results, telemetry] = await Promise.all([
      getJSON('/health'),
      getJSON('/api/v1/intelligence/stats'),
      getJSON('/api/v1/intelligence/results?limit=100'),
      getJSON('/api/v1/telemetry?limit=100'),
    ])

    setData({
      health,
      stats,
      results: results.results ?? [],
      telemetry,
      error: '',
      loading: false,
    })

    setLastUpdated(new Date())

    // Prometheus is optional in the recruiter-facing deployment.
    if (!PROMETHEUS_ENABLED) {
      setServiceMetrics([])
      setServiceMetricsError('Prometheus monitoring is disabled in the hosted demo.')
      return
    }

    try {
      const [availability, requests, serverErrors] = await Promise.all([
        queryPrometheus('up'),
        queryPrometheus(
          'sum by (service) (traceguard_http_requests_total)'
        ),
        queryPrometheus(
          'sum by (service) (traceguard_http_requests_total{status_code=~"5.."})'
        ),
      ])

      const serviceNames = [
        'auth-service',
        'payment-service',
        'database-service',
        'order-service',
      ]

      const jobNames: Record<string, string> = {
        'traceguard-auth': 'auth-service',
        'traceguard-payment': 'payment-service',
        'traceguard-database': 'database-service',
        'traceguard-order': 'order-service',
      }

      const metrics = serviceNames.map((name) => {
        const availabilityMetric = availability.find(
          (item) => jobNames[item.metric.job] === name
        )

        const requestMetric = requests.find(
          (item) => item.metric.service === name
        )

        const errorMetric = serverErrors.find(
          (item) => item.metric.service === name
        )

        return {
          name,
          up: availabilityMetric?.value[1] === '1',
          requests: Number(requestMetric?.value[1] ?? 0),
          errors: Number(errorMetric?.value[1] ?? 0),
        }
      })

      setServiceMetrics(metrics)
      setServiceMetricsError('')
    } catch (error) {
      setServiceMetrics([])
      setServiceMetricsError(
        error instanceof Error
          ? error.message
          : 'Unable to load Prometheus metrics'
      )
    }
  } catch (error) {
    setData((previous) => ({
      ...previous,
      loading: false,
      error: error instanceof Error
        ? error.message
        : 'Unable to reach the backend',
    }))
  }
}, [])





  useEffect(() => {
    void loadDashboard()
    const interval = window.setInterval(() => {
      void loadDashboard()
    }, 15000)
    return () => window.clearInterval(interval)
  }, [loadDashboard])

  useEffect(() => {
    let active = true

    async function loadShadowDashboard() {
      setShadowLoading(true)
      try {
        const params = new URLSearchParams({
          limit: '50',
          offset: '0',
          status: shadowOutcomeFilter,
        })
        if (shadowServiceFilter !== 'all') params.set('service_name', shadowServiceFilter)
        if (shadowAnomalyOnly) params.set('anomaly_only', 'true')

        const [status, stats, results] = await Promise.all([
          getJSON('/api/v1/shadow/status'),
          getJSON('/api/v1/shadow/stats'),
          getJSON(`/api/v1/shadow/results?${params.toString()}`),
        ])
        if (!active) return
        setShadowStatus(status)
        setShadowStats(stats)
        setShadowResults(results.results ?? [])
        setShadowTotal(results.total ?? 0)
        setShadowError('')
      } catch (error) {
        if (active) {
          setShadowError(error instanceof Error ? error.message : 'Unable to load shadow model data')
        }
      } finally {
        if (active) setShadowLoading(false)
      }
    }

    void loadShadowDashboard()
    const interval = window.setInterval(loadShadowDashboard, 10000)
    return () => {
      active = false
      window.clearInterval(interval)
    }
  }, [shadowServiceFilter, shadowOutcomeFilter, shadowAnomalyOnly, shadowRefreshToken])

  useEffect(() => {
    let active = true

    async function loadSnapshotShadowDashboard() {
      setSnapshotLoading(true)
      try {
        const params = new URLSearchParams({
          limit: '50',
          offset: '0',
          status: snapshotOutcomeFilter,
        })
        const [status, stats, results] = await Promise.all([
          getJSON('/api/v1/shadow/snapshots/status'),
          getJSON('/api/v1/shadow/snapshots/stats'),
          getJSON(`/api/v1/shadow/snapshots/results?${params.toString()}`),
        ])
        if (!active) return
        setSnapshotStatus(status)
        setSnapshotStats(stats)
        setSnapshotResults(results.results ?? [])
        setSnapshotTotal(results.total ?? 0)
        setSnapshotError('')
      } catch (error) {
        if (active) {
          setSnapshotError(error instanceof Error ? error.message : 'Unable to load cross-service snapshot data')
        }
      } finally {
        if (active) setSnapshotLoading(false)
      }
    }

    void loadSnapshotShadowDashboard()
    const interval = window.setInterval(loadSnapshotShadowDashboard, 10000)
    return () => {
      active = false
      window.clearInterval(interval)
    }
  }, [snapshotOutcomeFilter, snapshotRefreshToken])

  useEffect(() => {
    let active = true

    async function loadSnapshotMonitor() {
      setSnapshotMonitorLoading(true)
      try {
        const params = new URLSearchParams({
          limit: '100',
          offset: '0',
          status: snapshotMonitorStatusFilter,
          severity: snapshotMonitorSeverityFilter,
        })
        const [status, stats, findings, episodeStats, episodes] = await Promise.all([
          getJSON('/api/v1/shadow/snapshots/monitor/status'),
          getJSON('/api/v1/shadow/snapshots/monitor/stats'),
          getJSON(`/api/v1/shadow/snapshots/monitor/alerts?${params.toString()}`),
          getJSON('/api/v1/shadow/snapshots/monitor/episodes/stats'),
          getJSON('/api/v1/shadow/snapshots/monitor/episodes?limit=50&offset=0&status=all&severity=all'),
        ])
        if (!active) return
        setSnapshotMonitorStatus(status)
        setSnapshotMonitorStats(stats)
        setSnapshotMonitorFindings(findings.results ?? [])
        setSnapshotMonitorTotal(findings.total ?? 0)
        setSnapshotMonitorEpisodeStats(episodeStats)
        setSnapshotMonitorEpisodes(episodes.results ?? [])
        setSnapshotMonitorError('')
      } catch (error) {
        if (active) {
          setSnapshotMonitorError(error instanceof Error ? error.message : 'Unable to load shadow findings')
        }
      } finally {
        if (active) setSnapshotMonitorLoading(false)
      }
    }

    void loadSnapshotMonitor()
    const interval = window.setInterval(loadSnapshotMonitor, 10000)
    return () => {
      active = false
      window.clearInterval(interval)
    }
  }, [snapshotMonitorStatusFilter, snapshotMonitorSeverityFilter, snapshotMonitorRefreshToken])

  useEffect(() => {
    let active = true

    async function loadNotifications() {
      setNotificationLoading(true)
      try {
        const response = await getJSON('/api/v1/notifications?limit=20&offset=0')
        if (!active) return
        setNotifications(response.notifications ?? [])
        setNotificationTotal(response.total ?? 0)
        setNotificationUnreadCount(response.unread_count ?? 0)
        setNotificationError('')
      } catch (error) {
        if (active) {
          setNotificationError(
            error instanceof Error ? error.message : 'Unable to load notifications'
          )
        }
      } finally {
        if (active) setNotificationLoading(false)
      }
    }

    loadNotifications()
    const interval = window.setInterval(loadNotifications, 10000)
    return () => {
      active = false
      window.clearInterval(interval)
    }
  }, [])


  useEffect(() => {
    let active = true

    async function loadAlertManagement() {

      setAlertRulesLoading(true)
      try {
        const [rulesResponse, eventsResponse, incidentsResponse] = await Promise.all([
          getJSON('/api/v1/alerts/rules'),
          getJSON(`/api/v1/alerts/events?limit=10&offset=${alertEventsPage * 10}`),
          getJSON('/api/v1/alerts/incidents?limit=20&offset=0&status=all'),
        ])

        if (!active) return
        setAlertRules(rulesResponse.rules ?? [])
        setAlertEvents(eventsResponse.events ?? [])
        setAlertEventsTotal(eventsResponse.total ?? 0)
        setAlertIncidents(incidentsResponse.incidents ?? [])
        setAlertIncidentsTotal(incidentsResponse.total ?? 0)
        setAlertRulesError('')
      } catch (error) {
        if (active) {
          setAlertRulesError(
            error instanceof Error ? error.message : 'Unable to load alert rules'
          )
        }
      } finally {
        if (active) setAlertRulesLoading(false)
      }
    }

    loadAlertManagement()
    const interval = window.setInterval(loadAlertManagement, 15000)

    return () => {
      active = false
      window.clearInterval(interval)
    }
  }, [alertEventsPage])


  useEffect(() => {
    let active = true
    const pageSize = 10

    async function loadAssessmentExplorer() {
      setAssessmentLoading(true)

      try {
        const params = new URLSearchParams({
          limit: String(pageSize),
          offset: String(assessmentPage * pageSize),
        })

        if (assessmentServiceFilter !== 'all') {
          params.set('service_name', assessmentServiceFilter)
        }

        if (assessmentFilter !== 'all') {
          params.set('assessment', assessmentFilter)
        }

        if (assessmentScenarioFilter !== 'all') {
          params.set('predicted_scenario', assessmentScenarioFilter)
        }

        if (search.trim()) {
          params.set('search', search.trim())
        }

        const response = await getJSON(
          `/api/v1/intelligence/results?${params.toString()}`
        )

        if (!active) return

        setAssessmentResults(response.results ?? [])
        setAssessmentTotal(response.total ?? 0)
        setAssessmentError('')
      } catch (error) {
        if (active) {
          setAssessmentError(
            error instanceof Error
              ? error.message
              : 'Unable to load assessment history'
          )
        }
      } finally {
        if (active) {
          setAssessmentLoading(false)
        }
      }
    }

    loadAssessmentExplorer()

    const interval = window.setInterval(loadAssessmentExplorer, 15000)

    return () => {
      active = false
      window.clearInterval(interval)
    }
  }, [
    assessmentPage,
    assessmentFilter,
    assessmentServiceFilter,
    assessmentScenarioFilter,
    search,
  ])



  useEffect(() => {
    let active = true
    const pageSize = 10

    async function loadTelemetryExplorer() {
      setTelemetryLoading(true)

      try {
        const params = new URLSearchParams({
          limit: String(pageSize),
          offset: String(telemetryPage * pageSize),
        })

        if (telemetryServiceFilter !== 'all') {
          params.set('service_name', telemetryServiceFilter)
        }

        if (telemetryStatusFilter !== 'all') {
          params.set('status', telemetryStatusFilter)
        }

        const response: TelemetryResponse = await getJSON(
          `/api/v1/telemetry?${params.toString()}`
        )

        if (!active) return

        setTelemetryEvents(response.events ?? [])
        setTelemetryTotal(response.total ?? 0)
        setTelemetryExplorerError('')
      } catch (error) {
        if (active) {
          setTelemetryExplorerError(
            error instanceof Error
              ? error.message
              : 'Unable to load telemetry records'
          )
        }
      } finally {
        if (active) setTelemetryLoading(false)
      }
    }

    loadTelemetryExplorer()

    const interval = window.setInterval(loadTelemetryExplorer, 15000)

    return () => {
      active = false
      window.clearInterval(interval)
    }
  }, [telemetryPage, telemetryServiceFilter, telemetryStatusFilter])


  
useEffect(() => {
  const updateActiveSection = () => {
    const sections = NAVIGATION_ITEMS
      .map((item) => ({
        id: item.id,
        element: document.getElementById(item.id),
      }))
      .filter(
        (item): item is { id: string; element: HTMLElement } =>
          item.element !== null
      )
      .sort(
        (a, b) =>
          a.element.getBoundingClientRect().top -
          b.element.getBoundingClientRect().top
      )

    let currentSection = 'overview'

    sections.forEach(({ id, element }) => {
      if (element.getBoundingClientRect().top <= 160) {
        currentSection = id
      }
    })

    setActiveSection(currentSection)
  }

  updateActiveSection()

  window.addEventListener('scroll', updateActiveSection, {
    passive: true,
  })
  window.addEventListener('resize', updateActiveSection)

  return () => {
    window.removeEventListener('scroll', updateActiveSection)
    window.removeEventListener('resize', updateActiveSection)
  }
}, [])


useEffect(() => {
  let active = true

  async function loadTraffic() {
    if (!PROMETHEUS_ENABLED) {
      if (active) {
        setTrafficData([])
        setLatencyData([])
        setTrafficError('Prometheus traffic charts are disabled in the hosted demo.')
      }
      return
    }

    try {
      const rangeSeconds: Record<string, number> = {
        '15m': 900,
        '1h': 3600,
        '6h': 21600,
      }

      const stepSeconds: Record<string, number> = {
        '15m': 15,
        '1h': 60,
        '6h': 300,
      }

      const end = Math.floor(Date.now() / 1000)
      const start = end - rangeSeconds[trafficRange]
      const step = stepSeconds[trafficRange]

      const [requestSeries, statusSeries, p95Series] = await Promise.all([
        queryPrometheusRange(
          'sum by (service) (rate(traceguard_http_requests_total[1m]))',
          start,
          end,
          step
        ),
        queryPrometheusRange(
          'sum by (status_code) (rate(traceguard_http_requests_total[1m]))',
          start,
          end,
          step
        ),
        queryPrometheusRange(
          'histogram_quantile(0.95, sum by (le, service) (rate(traceguard_http_request_duration_seconds_bucket[5m])))',
          start,
          end,
          step
        ),
      ])

      const points = new Map<number, TrafficPoint>()

      function getPoint(timestamp: number): TrafficPoint {
        if (!points.has(timestamp)) {
          points.set(timestamp, {
            timestamp,
            time: new Date(timestamp * 1000).toLocaleTimeString([], {
              hour: '2-digit',
              minute: '2-digit',
            }),
            'auth-service': 0,
            'payment-service': 0,
            'database-service': 0,
            'order-service': 0,
            'auth-p95': 0,
            'payment-p95': 0,
            'database-p95': 0,
            'order-p95': 0,
            successful: 0,
            failed: 0,
          })
        }

        return points.get(timestamp)!
      }

      requestSeries.forEach((series) => {
        const service = series.metric.service

        series.values.forEach(([timestamp, value]) => {
          const point = getPoint(timestamp)
          if (service in point) {
            point[service] = Number(value)
          }
        })
      })

      statusSeries.forEach((series) => {
        const isSuccessful = series.metric.status_code?.startsWith('2')

        series.values.forEach(([timestamp, value]) => {
          const point = getPoint(timestamp)

          if (isSuccessful) {
            point.successful += Number(value)
          } else {
            point.failed += Number(value)
          }
        })
      })


      p95Series.forEach((series) => {
        const service = series.metric.service

        series.values.forEach(([timestamp, value]) => {
          const point = getPoint(timestamp)

          if (service) {
            const key = `${service.replace('-service', '')}-p95`
            if (key in point) {
              const parsedValue = Number(value)
              point[key] = Number.isFinite(parsedValue) ? parsedValue : 0
            }
          }
        })
      })


      if (active) {
        setTrafficData(
          Array.from(points.values()).sort(
            (a, b) => a.timestamp - b.timestamp
          )
        )

        setLatencyData(
          Array.from(points.values()).sort(
            (a, b) => a.timestamp - b.timestamp
          )
        )

        setTrafficError('')
      }
    } catch (error) {
      if (active) {
        setTrafficError(
          error instanceof Error ? error.message : 'Unable to load traffic metrics'
        )
      }
    }
  }

  loadTraffic()

  const interval = window.setInterval(loadTraffic, 15000)

  return () => {
    active = false
    window.clearInterval(interval)
  }
}, [trafficRange])


  const anomalyCount = data.results.filter((item) => item.is_anomaly).length
  const normalCount = data.results.length - anomalyCount

  const chartData = useMemo(() => {
    return [...data.results]
      .filter((item) => item.timestamp)
      .reverse()
      .slice(-30)
      .map((item, index) => ({
        index: index + 1,
        anomaly: item.is_anomaly ? 1 : 0,
        confidence: Number(item.classification_confidence ?? 0) * 100,
      }))
  }, [data.results])

  // const filteredResults = data.results.filter((item) => {
  //   const term = search.toLowerCase()

  //   const matchesSearch =
  //     (item.service_name ?? '').toLowerCase().includes(term) ||
  //     (item.predicted_scenario ?? '').toLowerCase().includes(term)

  //   const matchesFilter =
  //     assessmentFilter === 'all' ||
  //     (assessmentFilter === 'anomaly' && item.is_anomaly === true) ||
  //     (assessmentFilter === 'normal' && item.is_anomaly === false)

  //   return matchesSearch && matchesFilter
  // })
    const filteredResults = assessmentResults


  const scenarioData = useMemo(() => {
    const counts = new Map<string, number>()

    data.results.forEach((item) => {
      const scenario = item.predicted_scenario ?? 'unknown'
      counts.set(scenario, (counts.get(scenario) ?? 0) + 1)
    })

    return Array.from(counts.entries())
      .map(([scenario, count]) => ({ scenario, count }))
      .sort((a, b) => b.count - a.count)
  }, [data.results])

  const shadowDerived = useMemo(() => {
    const successful = shadowResults.filter((item) => item.status === 'success')
    const disagreements = successful.filter((item) =>
      item.production.predicted_scenario !== item.shadow.predicted_scenario ||
      item.production.is_anomaly !== item.shadow.is_anomaly
    ).length
    const anomalyCount = successful.filter((item) => item.shadow.is_anomaly === true).length
    const scenarioCounts = new Map<string, number>()
    successful.forEach((item) => {
      const scenario = item.shadow.predicted_scenario ?? 'unknown'
      scenarioCounts.set(scenario, (scenarioCounts.get(scenario) ?? 0) + 1)
    })
    return {
      successfulCount: successful.length,
      disagreements,
      anomalyCount,
      scenarios: Array.from(scenarioCounts.entries())
        .map(([scenario, count]) => ({ scenario, count }))
        .sort((a, b) => b.count - a.count),
    }
  }, [shadowResults])

  const shadowSuccessRate = shadowStats && shadowStats.total_records > 0
    ? (shadowStats.successful / shadowStats.total_records) * 100
    : 0

  const snapshotDerived = useMemo(() => {
    const successful = snapshotResults.filter((item) => item.status === 'success')
    const scenarioCounts = new Map<string, number>()
    const serviceCounts = new Map<string, number>()
    let predictionCount = 0
    successful.forEach((record) => {
      ;(record.inference?.predictions ?? []).forEach((prediction) => {
        predictionCount += 1
        scenarioCounts.set(prediction.predicted_scenario, (scenarioCounts.get(prediction.predicted_scenario) ?? 0) + 1)
        serviceCounts.set(prediction.service_name, (serviceCounts.get(prediction.service_name) ?? 0) + 1)
      })
    })
    const total = snapshotStats?.total_snapshots ?? 0
    const successRate = total > 0 ? ((snapshotStats?.successful ?? 0) / total) * 100 : 0
    return {
      successfulInView: successful.length,
      predictionCount,
      successRate,
      scenarios: Array.from(scenarioCounts.entries())
        .map(([scenario, count]) => ({ scenario, count }))
        .sort((a, b) => b.count - a.count),
      services: Array.from(serviceCounts.entries())
        .map(([service, count]) => ({ service, count }))
        .sort((a, b) => b.count - a.count),
    }
  }, [snapshotResults, snapshotStats])


  async function transitionSnapshotMonitorFinding(
    findingId: number,
    action: 'acknowledge' | 'resolve',
  ) {
    setSnapshotMonitorActionId(findingId)
    setSnapshotMonitorNotice('')
    setSnapshotMonitorError('')
    try {
      const response = await fetch(
        `${API}/api/v1/shadow/snapshots/monitor/alerts/${findingId}/${action}`,
        { method: 'POST' },
      )
      const payload = await response.json().catch(() => ({}))
      if (!response.ok) {
        const detail = typeof payload.detail === 'string' ? payload.detail : `HTTP ${response.status}`
        throw new Error(detail)
      }
      setSnapshotMonitorFindings((current) => current.map((item) => item.id === findingId ? payload : item))
      setSnapshotMonitorNotice(action === 'acknowledge' ? 'Shadow finding acknowledged.' : 'Shadow finding resolved.')
      setSnapshotMonitorRefreshToken((value) => value + 1)
    } catch (error) {
      setSnapshotMonitorError(error instanceof Error ? error.message : 'Unable to update shadow finding')
    } finally {
      setSnapshotMonitorActionId(null)
    }
  }

  async function transitionSnapshotMonitorEpisode(
    episodeId: number,
    action: 'acknowledge' | 'resolve',
  ) {
    setSnapshotMonitorEpisodeActionId(episodeId)
    setSnapshotMonitorNotice('')
    setSnapshotMonitorError('')
    try {
      const response = await fetch(
        `${API}/api/v1/shadow/snapshots/monitor/episodes/${episodeId}/${action}`,
        { method: 'POST' },
      )
      const payload = await response.json().catch(() => ({}))
      if (!response.ok) {
        const detail = typeof payload.detail === 'string' ? payload.detail : `HTTP ${response.status}`
        throw new Error(detail)
      }
      setSnapshotMonitorEpisodes((current) => current.map((item) => item.id === episodeId ? payload : item))
      setSnapshotMonitorNotice(action === 'acknowledge' ? 'Correlated episode acknowledged.' : 'Correlated episode resolved.')
      setSnapshotMonitorRefreshToken((value) => value + 1)
    } catch (error) {
      setSnapshotMonitorError(error instanceof Error ? error.message : 'Unable to update correlated episode')
    } finally {
      setSnapshotMonitorEpisodeActionId(null)
    }
  }

  function resetAlertRuleForm() {
    setAlertRuleForm({
      name: '',
      metric: 'cpu_percent',
      operator: '>',
      threshold: '80',
      service_name: 'all',
      predicted_scenario: 'all',
      cooldown_seconds: '300',
    })
    setEditingAlertRuleId(null)
    setAlertFormOpen(false)
  }

  function beginEditAlertRule(rule: AlertRule) {
    setAlertRuleForm({
      name: rule.name,
      metric: rule.metric,
      operator: rule.operator,
      threshold: String(rule.threshold),
      service_name: rule.service_name ?? 'all',
      predicted_scenario: rule.predicted_scenario ?? 'all',
      cooldown_seconds: String(rule.cooldown_seconds),
    })
    setEditingAlertRuleId(rule.id)
    setAlertFormOpen(true)
    setAlertRuleNotice('')
    document.getElementById('alert-rule-form')?.scrollIntoView({ behavior: 'smooth', block: 'center' })
  }

  async function submitAlertRule(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    setAlertRuleSaving(true)
    setAlertRulesError('')
    setAlertRuleNotice('')

    const payload = {
      name: alertRuleForm.name.trim(),
      metric: alertRuleForm.metric,
      operator: alertRuleForm.operator,
      threshold: Number(alertRuleForm.threshold),
      service_name: alertRuleForm.service_name === 'all' ? null : alertRuleForm.service_name,
      predicted_scenario: alertRuleForm.predicted_scenario === 'all' ? null : alertRuleForm.predicted_scenario,
      cooldown_seconds: Number(alertRuleForm.cooldown_seconds),
    }

    try {
      const isEditing = editingAlertRuleId !== null
      const path = isEditing
        ? `/api/v1/alerts/rules/${editingAlertRuleId}`
        : '/api/v1/alerts/rules'
      const response = await fetch(`${API}${path}`, {
        method: isEditing ? 'PUT' : 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      })
      const result = await response.json().catch(() => ({}))
      if (!response.ok) {
        throw new Error(result.detail ?? `Request failed with HTTP ${response.status}`)
      }

      const savedRule: AlertRule = result.rule
      setAlertRules((previous) => isEditing
        ? previous.map((rule) => rule.id === savedRule.id ? savedRule : rule)
        : [savedRule, ...previous]
      )
      setAlertRuleNotice(isEditing ? 'Alert rule updated successfully.' : 'Alert rule created successfully.')
      resetAlertRuleForm()
    } catch (error) {
      setAlertRulesError(error instanceof Error ? error.message : 'Unable to save alert rule')
    } finally {
      setAlertRuleSaving(false)
    }
  }

  async function toggleAlertRule(rule: AlertRule) {
    setAlertRulesError('')
    setAlertRuleNotice('')
    try {
      const response = await fetch(`${API}/api/v1/alerts/rules/${rule.id}/enabled`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ enabled: !rule.enabled }),
      })
      const result = await response.json().catch(() => ({}))
      if (!response.ok) {
        throw new Error(result.detail ?? `Request failed with HTTP ${response.status}`)
      }
      setAlertRules((previous) => previous.map((item) => item.id === rule.id ? result.rule : item))
      setAlertRuleNotice(result.rule.enabled ? 'Alert rule enabled.' : 'Alert rule paused.')
    } catch (error) {
      setAlertRulesError(error instanceof Error ? error.message : 'Unable to update alert rule')
    }
  }

  async function updateIncidentStatus(incident: AlertIncident, status: AlertIncident['status']) {
    setAlertRulesError('')
    setAlertRuleNotice('')
    try {
      const response = await fetch(`${API}/api/v1/alerts/incidents/${incident.id}/status`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ status }),
      })
      const result = await response.json().catch(() => ({}))
      if (!response.ok) {
        throw new Error(result.detail ?? `Request failed with HTTP ${response.status}`)
      }
      setAlertIncidents((previous) => previous.map((item) => item.id === incident.id ? result.incident : item))
      const label = status === 'acknowledged' ? 'acknowledged' : status === 'resolved' ? 'resolved' : 'reopened'
      setAlertRuleNotice(`Incident #${incident.id} ${label}.`)
    } catch (error) {
      setAlertRulesError(error instanceof Error ? error.message : 'Unable to update incident')
    }
  }

  async function loadIncidentDetail(incident: AlertIncident) {
    setIncidentDetailLoading(true)
    setIncidentDetailError('')
    try {
      const response = await fetch(`${API}/api/v1/alerts/incidents/${incident.id}`)
      const result = await response.json().catch(() => ({}))
      if (!response.ok) {
        throw new Error(result.detail ?? `Request failed with HTTP ${response.status}`)
      }
      setSelectedIncidentDetail(result as IncidentDetail)
    } catch (error) {
      setIncidentDetailError(error instanceof Error ? error.message : 'Unable to load incident evidence')
    } finally {
      setIncidentDetailLoading(false)
    }
  }

  async function markNotificationRead(notification: AlertNotification) {
    if (notification.read_at) return
    try {
      const response = await fetch(`${API}/api/v1/notifications/${notification.id}/read`, {
        method: 'PATCH',
      })
      const result = await response.json().catch(() => ({}))
      if (!response.ok) {
        throw new Error(result.detail ?? `Request failed with HTTP ${response.status}`)
      }
      setNotifications((previous) => previous.map((item) =>
        item.id === notification.id ? result.notification : item
      ))
      setNotificationUnreadCount(result.unread_count ?? Math.max(0, notificationUnreadCount - 1))
    } catch (error) {
      setNotificationError(error instanceof Error ? error.message : 'Unable to mark notification as read')
    }
  }

  async function markAllNotificationsRead() {
    try {
      const response = await fetch(`${API}/api/v1/notifications/read-all`, { method: 'POST' })
      const result = await response.json().catch(() => ({}))
      if (!response.ok) {
        throw new Error(result.detail ?? `Request failed with HTTP ${response.status}`)
      }
      setNotifications((previous) => previous.map((item) => ({
        ...item,
        read_at: item.read_at ?? new Date().toISOString(),
      })))
      setNotificationUnreadCount(result.unread_count ?? 0)
    } catch (error) {
      setNotificationError(error instanceof Error ? error.message : 'Unable to mark notifications as read')
    }
  }

  async function openNotification(notification: AlertNotification) {
    await markNotificationRead(notification)
    setAlertsOpen(false)
    if (notification.incident_id !== null) {
      await loadIncidentDetail({ id: notification.incident_id } as AlertIncident)
      document.getElementById('alert-rules')?.scrollIntoView({ behavior: 'smooth', block: 'start' })
    }
  }

  async function deleteAlertRule(rule: AlertRule) {
    if (!window.confirm(`Delete the rule “${rule.name}”? Existing alert history will be retained.`)) return
    setAlertRulesError('')
    setAlertRuleNotice('')
    try {
      const response = await fetch(`${API}/api/v1/alerts/rules/${rule.id}`, { method: 'DELETE' })
      const result = await response.json().catch(() => ({}))
      if (!response.ok) {
        throw new Error(result.detail ?? `Request failed with HTTP ${response.status}`)
      }
      setAlertRules((previous) => previous.filter((item) => item.id !== rule.id))
      if (editingAlertRuleId === rule.id) resetAlertRuleForm()
      setAlertRuleNotice('Alert rule deleted. Existing alert history has been retained.')
    } catch (error) {
      setAlertRulesError(error instanceof Error ? error.message : 'Unable to delete alert rule')
    }
  }

  return (
    <div className="min-h-screen bg-[#080e0d] text-slate-100">
      <aside className="fixed inset-y-0 left-0 z-20 hidden w-64 border-r border-white/[0.07] bg-[#0b1211] lg:flex lg:flex-col">
        <div className="flex h-20 items-center gap-3 border-b border-white/[0.07] px-6">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-emerald-400/10 text-emerald-400">
            <Activity size={23} />
          </div>
          <div>
            <h1 className="text-lg font-bold tracking-wide">TRACEGUARD</h1>
            <p className="text-[10px] tracking-[0.24em] text-slate-500">AI OBSERVABILITY</p>
          </div>
        </div>

        <div className="px-4 py-7">
          <p className="mb-3 px-3 text-[10px] font-semibold tracking-[0.2em] text-slate-600">MONITORING</p>
          <nav className="space-y-1">

          {NAVIGATION_ITEMS.map((item) => {
            const Icon = item.icon
            const isActive = activeSection === item.id

            return (
              <a
                key={item.id}
                href={`#${item.id}`}
                className={`flex items-center gap-3 rounded-xl border px-3 py-3 text-sm font-medium transition ${
                  isActive
                    ? 'border-emerald-400/15 bg-emerald-400/10 text-emerald-300'
                    : 'border-transparent text-slate-400 hover:bg-white/[0.04] hover:text-white'
                }`}
              >
                <Icon size={18} />
                {item.label}
              </a>
            )
          })}

          </nav>
        </div>

        <div className="mt-auto p-4">
          <div className="rounded-2xl border border-emerald-400/10 bg-emerald-400/[0.04] p-4">
            <div className="mb-2 flex items-center gap-2 text-emerald-300">
              <ShieldCheck size={17} />
              <span className="text-xs font-semibold">Intelligence Engine</span>
            </div>
            <p className="text-xs leading-5 text-slate-500">
              ML-powered anomaly detection and scenario classification.
            </p>
            <div className="mt-3 flex items-center gap-2 text-[11px] text-emerald-400">
              <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
              Model integration
            </div>
          </div>
          <p className="mt-5 px-2 text-[10px] text-slate-600">TRACEGUARD · PROJECT DASHBOARD</p>
        </div>
      </aside>

      <main className="min-h-screen lg:pl-64">
        <header className="sticky top-0 z-10 flex h-20 items-center justify-between border-b border-white/[0.07] bg-[#080e0d]/90 px-5 backdrop-blur-xl md:px-9">
          <div>
            <p className="text-xs text-slate-500">Monitoring / Overview</p>
            <h2 className="mt-1 text-lg font-semibold tracking-tight">System Overview</h2>
          </div>
          <div className="flex items-center gap-3">
            <div className="hidden items-center gap-2 rounded-full border border-white/[0.08] px-3 py-2 text-xs text-slate-400 sm:flex">
              <span className={`h-2 w-2 rounded-full ${data.health?.status === 'ok' ? 'bg-emerald-400' : 'bg-amber-400'}`} />
              {data.health?.status === 'ok' ? 'API Connected' : 'Checking API'}
            </div>


            <button
              onClick={loadDashboard}
              className="rounded-xl border border-white/10 p-2.5 text-slate-400 transition hover:border-emerald-400/30 hover:text-emerald-300"
              title="Refresh dashboard"
            >
              <RefreshCw size={17} />
            </button>
            <button
              type="button"
              onClick={() => setAlertsOpen((open) => !open)}
              aria-label="Open alert center"
              aria-expanded={alertsOpen}
              className="relative rounded-xl border border-white/10 p-2.5 text-slate-400 transition hover:border-amber-400/30 hover:text-amber-300"
            >
              <Bell size={17} />

              {notificationUnreadCount > 0 && (
                <span className="absolute -right-1 -top-1 flex h-4 min-w-4 items-center justify-center rounded-full bg-amber-400 px-1 text-[9px] font-bold text-[#101917]">
                  {notificationUnreadCount > 99 ? '99+' : notificationUnreadCount}
                </span>
              )}
            </button>

            <div className="hidden h-9 w-9 items-center justify-center rounded-full bg-emerald-400/10 text-sm font-semibold text-emerald-300 sm:flex">
              TG
            </div>
          </div>
        </header>


        {alertsOpen && (
          <div className="fixed inset-0 z-[60]">
            <button
              type="button"
              aria-label="Close notifications"
              onClick={() => setAlertsOpen(false)}
              className="absolute inset-0 bg-black/50 backdrop-blur-[2px]"
            />

            <div className="absolute right-3 top-24 flex max-h-[calc(100vh-8rem)] w-[min(460px,calc(100vw-1.5rem))] flex-col overflow-hidden rounded-2xl border border-white/10 bg-[#101917] shadow-2xl sm:right-6">
              <div className="flex items-center justify-between border-b border-white/[0.07] p-5">
                <div>
                  <h3 className="font-semibold">Notifications</h3>
                  <p className="mt-1 text-xs text-slate-500">Triggered alert events and incident updates</p>
                </div>
                <div className="flex items-center gap-2">
                  {notificationUnreadCount > 0 && (
                    <button
                      type="button"
                      onClick={markAllNotificationsRead}
                      className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-400/20 px-2.5 py-2 text-[10px] font-semibold text-emerald-300 hover:bg-emerald-400/[0.06]"
                    >
                      <CheckCheck size={13} /> Mark all read
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() => setAlertsOpen(false)}
                    aria-label="Close"
                    className="rounded-lg border border-white/10 p-2 text-slate-400 hover:text-white"
                  >
                    <X size={16} />
                  </button>
                </div>
              </div>

              <div className="flex items-center justify-between border-b border-white/[0.06] px-5 py-3">
                <span className="text-xs text-slate-400">Unread notifications</span>
                <span className="text-sm font-semibold text-amber-300">{notificationUnreadCount}</span>
              </div>

              {notificationError && (
                <div className="mx-4 mt-4 rounded-xl border border-amber-400/20 bg-amber-400/[0.06] p-3 text-xs text-amber-300">
                  {notificationError}
                </div>
              )}

              <div className="flex-1 space-y-3 overflow-y-auto p-4">
                {notificationLoading && notifications.length === 0 ? (
                  <p className="py-10 text-center text-sm text-slate-500">Loading notifications...</p>
                ) : notifications.length > 0 ? (
                  notifications.map((notification) => {
                    const severityClass = notification.severity === 'critical'
                      ? 'bg-red-400/10 text-red-300'
                      : notification.severity === 'high'
                        ? 'bg-orange-400/10 text-orange-300'
                        : 'bg-amber-400/10 text-amber-300'
                    return (
                      <div
                        key={notification.id}
                        className={`rounded-xl border p-4 transition ${notification.read_at ? 'border-white/[0.07] bg-white/[0.015]' : 'border-emerald-400/15 bg-emerald-400/[0.035]'}`}
                      >
                        <div className="flex items-start justify-between gap-3">
                          <div className="min-w-0">
                            <div className="flex flex-wrap items-center gap-2">
                              <span className="text-xs font-semibold text-slate-100">{notification.title}</span>
                              {!notification.read_at && <span className="h-1.5 w-1.5 rounded-full bg-emerald-300" />}
                            </div>
                            <p className="mt-1 text-[11px] text-slate-400">{notification.rule_id ? `Rule #${notification.rule_id}` : 'Alert event'} · Event #{notification.event_id}</p>
                          </div>
                          <span className={`shrink-0 rounded-full px-2 py-1 text-[9px] font-semibold uppercase ${severityClass}`}>{notification.severity}</span>
                        </div>
                        <p className="mt-3 text-xs leading-5 text-slate-300">{notification.message}</p>
                        <div className="mt-3 flex items-center justify-between gap-3">
                          <span className="text-[10px] text-slate-500">{formatTime(notification.created_at)} · {(notification.predicted_scenario ?? 'scenario unavailable').replaceAll('_', ' ')}</span>
                          {notification.incident_id !== null ? (
                            <button
                              type="button"
                              onClick={() => openNotification(notification)}
                              className="shrink-0 rounded-lg border border-sky-400/20 px-2.5 py-1.5 text-[10px] font-semibold text-sky-300 hover:bg-sky-400/[0.06]"
                            >
                              Incident #{notification.incident_id}
                            </button>
                          ) : (
                            <button
                              type="button"
                              onClick={() => markNotificationRead(notification)}
                              disabled={Boolean(notification.read_at)}
                              className="shrink-0 rounded-lg border border-white/10 px-2.5 py-1.5 text-[10px] text-slate-300 disabled:opacity-40"
                            >
                              {notification.read_at ? 'Read' : 'Mark read'}
                            </button>
                          )}
                        </div>
                      </div>
                    )
                  })
                ) : (
                  <div className="py-10 text-center">
                    <ShieldCheck size={30} className="mx-auto text-emerald-400" />
                    <p className="mt-3 text-sm text-slate-300">You're all caught up</p>
                    <p className="mt-1 text-xs text-slate-500">New notifications will appear when alert rules trigger.</p>
                  </div>
                )}
              </div>

              <div className="flex items-center justify-between border-t border-white/[0.07] p-4">
                <span className="text-[10px] text-slate-500">{notificationTotal} stored notification{notificationTotal === 1 ? '' : 's'}</span>
                <button
                  type="button"
                  onClick={() => {
                    setAlertsOpen(false)
                    document.getElementById('alert-rules')?.scrollIntoView({ behavior: 'smooth' })
                  }}
                  className="rounded-xl border border-emerald-400/20 bg-emerald-400/10 px-4 py-2.5 text-xs font-semibold text-emerald-300 transition hover:bg-emerald-400/15"
                >
                  View incident queue
                </button>
              </div>
            </div>
          </div>
        )}


        <nav className="fixed bottom-0 left-0 right-0 z-50 border-t border-white/[0.08] bg-[#0b1211]/95 px-2 pb-[env(safe-area-inset-bottom)] backdrop-blur-xl lg:hidden">
          <div className="mx-auto grid max-w-2xl grid-cols-6">
            {NAVIGATION_ITEMS.map((item) => {
              const Icon = item.icon
              const isActive = activeSection === item.id

              return (
                <a
                  key={item.id}
                  href={`#${item.id}`}
                  className={`flex flex-col items-center justify-center gap-1 py-3 text-[9px] transition ${
                    isActive
                      ? 'text-emerald-300'
                      : 'text-slate-500 hover:text-slate-300'
                  }`}
                >
                  <Icon size={19} />
                  <span>{item.label}</span>
                  {isActive && (
                    <span className="h-1 w-1 rounded-full bg-emerald-400" />
                  )}
                </a>
              )
            })}
          </div>
        </nav>


        <div className="mx-auto max-w-[1600px] space-y-7 p-5 pb-24 md:p-9 md:pb-24 lg:pb-9">
          <section id="overview" className="relative scroll-mt-24 overflow-hidden rounded-3xl border border-emerald-300/15 bg-gradient-to-br from-[#12362c] via-[#10251f] to-[#111a19] p-7 md:p-9">
            <div className="pointer-events-none absolute -right-20 -top-32 h-80 w-80 rounded-full bg-emerald-400/10 blur-3xl" />
            <div className="relative flex flex-col justify-between gap-6 md:flex-row md:items-center">
              <div>
                <div className="mb-4 inline-flex items-center gap-2 rounded-full border border-emerald-300/20 bg-emerald-300/10 px-3 py-1.5 text-[10px] font-semibold tracking-[0.16em] text-emerald-300">
                  <CircleDot size={12} /> LIVE OBSERVABILITY
                </div>
                <h2 className="max-w-xl text-3xl font-semibold tracking-tight md:text-4xl">
                  Understand your systems.
                  <span className="block text-emerald-300">Detect issues before they escalate.</span>
                </h2>
                <p className="mt-4 max-w-xl text-sm leading-6 text-slate-400">
                  Monitor telemetry, identify anomalous behaviour, and investigate
                  AI-generated scenario predictions across your services.
                </p>
              </div>
              <div className="relative min-w-48 rounded-2xl border border-white/10 bg-black/20 p-5 backdrop-blur-sm">
                <p className="text-xs text-slate-400">Platform status</p>
                <div className="mt-3 flex items-center gap-2">
                  <span className={`h-2.5 w-2.5 rounded-full ${data.health?.status === 'ok' ? 'bg-emerald-400 shadow-[0_0_12px_#34d399]' : 'bg-amber-400'}`} />
                  <span className="text-xl font-semibold">
                    {data.health?.status === 'ok' ? 'Operational' : 'Unverified'}
                  </span>
                </div>
                <p className="mt-3 text-[11px] text-slate-500">
                  {lastUpdated ? `Updated ${lastUpdated.toLocaleTimeString()}` : 'Waiting for API data'}
                </p>
              </div>
            </div>
          </section>

          {data.error && (
            <div className="flex items-center gap-3 rounded-xl border border-amber-400/20 bg-amber-400/[0.06] p-4 text-sm text-amber-300">
              <AlertTriangle size={18} />
              Backend connection issue: {data.error}
            </div>
          )}

          <section>
            <div className="mb-4 flex items-center justify-between">
              <div>
                <h3 className="font-semibold">Performance at a glance</h3>
                <p className="mt-1 text-xs text-slate-500">Live figures from the TraceGuard API</p>
              </div>
              <span className="text-[10px] tracking-wider text-slate-500">AUTO-REFRESH · 15 SEC</span>
            </div>

            <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
              {[
                { label: 'Telemetry Events', value: data.health?.storage?.telemetry_records ?? data.telemetry?.total, icon: Activity, color: 'text-sky-300', bg: 'bg-sky-300/10', note: 'Stored events' },
                { label: 'AI Assessments', value: data.health?.storage?.intelligence_records ?? data.stats?.total, icon: Zap, color: 'text-violet-300', bg: 'bg-violet-300/10', note: 'Stored assessments' },
                { label: 'Anomalies Detected', value: anomalyCount, icon: AlertTriangle, color: 'text-amber-300', bg: 'bg-amber-300/10', note: 'In loaded results' },
                { label: 'Normal Assessments', value: normalCount, icon: ShieldCheck, color: 'text-emerald-300', bg: 'bg-emerald-300/10', note: 'In loaded results' },
              ].map((metric) => (
                <div key={metric.label} className="group rounded-2xl border border-white/[0.07] bg-[#101917] p-5 transition hover:-translate-y-1 hover:border-emerald-300/20">
                  <div className="flex items-center justify-between">
                    <p className="text-xs text-slate-400">{metric.label}</p>
                    <div className={`rounded-xl p-2.5 ${metric.bg} ${metric.color}`}>
                      <metric.icon size={19} />
                    </div>
                  </div>
                  <p className="mt-5 text-3xl font-semibold tracking-tight">
                    {data.loading ? '...' : formatNumber(metric.value)}
                  </p>
                  <p className="mt-2 text-[11px] text-slate-500">{metric.note}</p>
                </div>
              ))}
            </div>
          </section>



          <section id="telemetry" className="space-y-5 scroll-mt-24">
            <div className="flex flex-wrap items-end justify-between gap-3">
              <div>
                <h3 className="text-lg font-semibold">Traffic analytics</h3>
                <p className="mt-1 text-xs text-slate-500">
                  Live application request patterns from Prometheus
                </p>
              </div>

              <div className="flex gap-2 rounded-xl border border-white/[0.07] bg-[#101917] p-1">
                {['15m', '1h', '6h'].map((range) => (
                  <button
                    key={range}
                    onClick={() => setTrafficRange(range)}
                    className={`rounded-lg px-4 py-2 text-xs transition ${
                      trafficRange === range
                        ? 'bg-emerald-400/15 text-emerald-300'
                        : 'text-slate-500 hover:text-white'
                    }`}
                  >
                    {range}
                  </button>
                ))}
              </div>
            </div>

            {trafficError && (
              <div className="rounded-xl border border-amber-400/20 bg-amber-400/[0.06] p-3 text-xs text-amber-300">
                Traffic metrics unavailable: {trafficError}
              </div>
            )}

            <div className="grid gap-5 xl:grid-cols-2">
              <div className="rounded-2xl border border-white/[0.07] bg-[#101917] p-5">
                <h4 className="font-semibold">Request rate by service</h4>
                <p className="mt-1 text-xs text-slate-500">
                  Requests per second · 1-minute rate window
                </p>

                <div className="mt-5 h-72">
                  {trafficData.length > 0 ? (
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={trafficData}>
                        <CartesianGrid stroke="#ffffff0c" vertical={false} />
                        <XAxis
                          dataKey="time"
                          stroke="#64748b"
                          tickLine={false}
                          axisLine={false}
                          minTickGap={30}
                        />
                        <YAxis
                          stroke="#64748b"
                          tickLine={false}
                          axisLine={false}
                        />
                        <Tooltip
                          contentStyle={{
                            background: '#101917',
                            border: '1px solid #ffffff18',
                            borderRadius: 12,
                            color: '#e2e8f0',
                          }}
                          labelStyle={{ color: '#94a3b8' }}
                        />
                        <Legend wrapperStyle={{ fontSize: 11 }} />

                        <Line
                          type="monotone"
                          dataKey="auth-service"
                          name="Auth"
                          stroke="#34d399"
                          strokeWidth={2}
                          dot={false}
                        />
                        <Line
                          type="monotone"
                          dataKey="payment-service"
                          name="Payment"
                          stroke="#60a5fa"
                          strokeWidth={2}
                          dot={false}
                        />
                        <Line
                          type="monotone"
                          dataKey="database-service"
                          name="Database"
                          stroke="#c084fc"
                          strokeWidth={2}
                          dot={false}
                        />
                        <Line
                          type="monotone"
                          dataKey="order-service"
                          name="Order"
                          stroke="#fbbf24"
                          strokeWidth={2}
                          dot={false}
                        />
                      </LineChart>
                    </ResponsiveContainer>
                  ) : (
                    <div className="flex h-full items-center justify-center text-sm text-slate-500">
                      No request-rate history available for this period
                    </div>
                  )}
                </div>
              </div>

              <div className="rounded-2xl border border-white/[0.07] bg-[#101917] p-5">
                <h4 className="font-semibold">HTTP request outcomes</h4>
                <p className="mt-1 text-xs text-slate-500">
                  Successful 2xx responses versus other HTTP responses
                </p>

                <div className="mt-5 h-72">
                  {trafficData.length > 0 ? (
                    <ResponsiveContainer width="100%" height="100%">
                      <AreaChart data={trafficData}>
                        <CartesianGrid stroke="#ffffff0c" vertical={false} />
                        <XAxis
                          dataKey="time"
                          stroke="#64748b"
                          tickLine={false}
                          axisLine={false}
                          minTickGap={30}
                        />
                        <YAxis
                          stroke="#64748b"
                          tickLine={false}
                          axisLine={false}
                        />
                        <Tooltip
                          contentStyle={{
                            background: '#101917',
                            border: '1px solid #ffffff18',
                            borderRadius: 12,
                            color: '#e2e8f0',
                          }}
                          labelStyle={{ color: '#94a3b8' }}
                        />
                        <Legend wrapperStyle={{ fontSize: 11 }} />

                        <Area
                          type="monotone"
                          dataKey="successful"
                          name="Successful (2xx)"
                          stackId="1"
                          stroke="#34d399"
                          fill="#34d399"
                          fillOpacity={0.2}
                        />
                        <Area
                          type="monotone"
                          dataKey="failed"
                          name="Other responses"
                          stackId="1"
                          stroke="#f59e0b"
                          fill="#f59e0b"
                          fillOpacity={0.2}
                        />
                      </AreaChart>
                    </ResponsiveContainer>
                  ) : (
                    <div className="flex h-full items-center justify-center text-sm text-slate-500">
                      No HTTP outcome history available for this period
                    </div>
                  )}
                </div>
              </div>
            </div>


            <div className="rounded-2xl border border-white/[0.07] bg-[#101917] p-5">
              <h4 className="font-semibold">P95 response latency by service</h4>
              <p className="mt-1 text-xs text-slate-500">
                95th percentile response time · seconds
              </p>

              <div className="mt-5 h-72">
                {latencyData.length > 0 ? (
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={latencyData}>
                      <CartesianGrid stroke="#ffffff0c" vertical={false} />
                      <XAxis
                        dataKey="time"
                        stroke="#64748b"
                        tickLine={false}
                        axisLine={false}
                        minTickGap={30}
                      />
                      <YAxis
                        stroke="#64748b"
                        tickLine={false}
                        axisLine={false}
                        tickFormatter={(value) => `${value.toFixed(2)}s`}
                      />
                      <Tooltip
                        contentStyle={{
                          background: '#101917',
                          border: '1px solid #ffffff18',
                          borderRadius: 12,
                          color: '#e2e8f0',
                        }}
                        labelStyle={{ color: '#94a3b8' }}
                        formatter={(value) => [
                          `${Number(value).toFixed(3)} seconds`,
                          'P95 latency',
                        ]}
                      />
                      <Legend wrapperStyle={{ fontSize: 11 }} />

                      <Line type="monotone" dataKey="auth-p95" name="Auth" stroke="#34d399" strokeWidth={2} dot={false} />
                      <Line type="monotone" dataKey="payment-p95" name="Payment" stroke="#60a5fa" strokeWidth={2} dot={false} />
                      <Line type="monotone" dataKey="database-p95" name="Database" stroke="#c084fc" strokeWidth={2} dot={false} />
                      <Line type="monotone" dataKey="order-p95" name="Order" stroke="#fbbf24" strokeWidth={2} dot={false} />
                    </LineChart>
                  </ResponsiveContainer>
                ) : (
                  <div className="flex h-full items-center justify-center text-sm text-slate-500">
                    No latency history available for this period
                  </div>
                )}
              </div>
            </div>


            <div className="overflow-hidden rounded-2xl border border-white/[0.07] bg-[#101917]">
              <div className="flex flex-col justify-between gap-4 border-b border-white/[0.07] p-5 lg:flex-row lg:items-center">
                <div>
                  <h3 className="font-semibold">Telemetry Explorer</h3>
                  <p className="mt-1 text-xs text-slate-500">
                    Individual telemetry events stored by TraceGuard
                  </p>
                </div>

                <div className="flex flex-wrap gap-2">
                  <select
                    value={telemetryServiceFilter}
                    onChange={(event) => {
                      setTelemetryServiceFilter(event.target.value)
                      setTelemetryPage(0)
                      setExpandedTelemetry(null)
                    }}
                    className="rounded-xl border border-white/10 bg-[#0b1211] px-3 py-2.5 text-xs text-slate-300 outline-none focus:border-emerald-400/40"
                  >
                    <option value="all">All services</option>
                    <option value="auth-service">Auth Service</option>
                    <option value="payment-service">Payment Service</option>
                    <option value="database-service">Database Service</option>
                    <option value="order-service">Order Service</option>
                  </select>

                  <select
                    value={telemetryStatusFilter}
                    onChange={(event) => {
                      setTelemetryStatusFilter(event.target.value)
                      setTelemetryPage(0)
                      setExpandedTelemetry(null)
                    }}
                    className="rounded-xl border border-white/10 bg-[#0b1211] px-3 py-2.5 text-xs text-slate-300 outline-none focus:border-emerald-400/40"
                  >
                    <option value="all">All statuses</option>
                    <option value="healthy">Healthy</option>
                    <option value="degraded">Degraded</option>
                    <option value="down">Down</option>
                  </select>
                </div>
              </div>

              {telemetryExplorerError && (
                <div className="m-5 rounded-xl border border-amber-400/20 bg-amber-400/[0.06] p-3 text-xs text-amber-300">
                  {telemetryExplorerError}
                </div>
              )}

              <div className="overflow-x-auto">
                <table className="w-full min-w-[850px] text-left text-xs">
                  <thead className="bg-white/[0.02] text-[10px] uppercase tracking-wider text-slate-500">
                    <tr>
                      <th className="px-5 py-4 font-medium">Time</th>
                      <th className="px-5 py-4 font-medium">Service</th>
                      <th className="px-5 py-4 font-medium">Status</th>
                      <th className="px-5 py-4 font-medium">CPU</th>
                      <th className="px-5 py-4 font-medium">Memory</th>
                      <th className="px-5 py-4 font-medium">Latency</th>
                      <th className="px-5 py-4 font-medium">Error rate</th>
                    </tr>
                  </thead>

                  <tbody className="divide-y divide-white/[0.05]">
                    {telemetryEvents.map((event, index) => {
                      const rowKey = `${event.timestamp}-${event.service_name}-${event.host}-${index}`
                      const isExpanded = expandedTelemetry === rowKey

                      const statusStyle =
                        event.status === 'healthy'
                          ? 'bg-emerald-400/10 text-emerald-300'
                          : event.status === 'degraded'
                            ? 'bg-amber-400/10 text-amber-300'
                            : 'bg-red-400/10 text-red-300'

                      return (
                        <Fragment key={rowKey}>
                          <tr className="transition hover:bg-white/[0.02]">
                            <td className="whitespace-nowrap px-5 py-4 text-slate-500">
                              {formatTime(event.timestamp)}
                            </td>

                            <td className="px-5 py-4 font-medium text-slate-300">
                              <button
                                type="button"
                                onClick={() =>
                                  setExpandedTelemetry(isExpanded ? null : rowKey)
                                }
                                aria-expanded={isExpanded}
                                className="flex items-center gap-2 text-left hover:text-emerald-300"
                              >
                                <ChevronDown
                                  size={13}
                                  className={`transition-transform ${
                                    isExpanded ? 'rotate-180 text-emerald-300' : ''
                                  }`}
                                />
                                {event.service_name}
                              </button>
                            </td>

                            <td className="px-5 py-4">
                              <span className={`rounded-full px-2.5 py-1 text-[10px] ${statusStyle}`}>
                                {event.status}
                              </span>
                            </td>

                            <td className="px-5 py-4 tabular-nums text-slate-300">
                              {event.cpu_percent.toFixed(1)}%
                            </td>

                            <td className="px-5 py-4 tabular-nums text-slate-300">
                              {event.memory_percent.toFixed(1)}%
                            </td>

                            <td className="px-5 py-4 tabular-nums text-slate-300">
                              {event.latency_ms.toFixed(2)} ms
                            </td>

                            <td className="px-5 py-4 tabular-nums text-slate-300">
                              {(event.error_rate * 100).toFixed(2)}%
                            </td>
                          </tr>

                          {isExpanded && (
                            <tr className="bg-emerald-400/[0.025]">
                              <td colSpan={7} className="px-5 py-5">
                                <div className="grid gap-5 sm:grid-cols-3">
                                  <div>
                                    <p className="text-[10px] uppercase tracking-wider text-slate-500">
                                      Host
                                    </p>
                                    <p className="mt-2 text-sm text-slate-200">
                                      {event.host}
                                    </p>
                                  </div>

                                  <div>
                                    <p className="text-[10px] uppercase tracking-wider text-slate-500">
                                      Request rate
                                    </p>
                                    <p className="mt-2 text-sm text-slate-200">
                                      {event.request_rate.toFixed(2)} requests/sec
                                    </p>
                                  </div>

                                  <div>
                                    <p className="text-[10px] uppercase tracking-wider text-slate-500">
                                      Full timestamp
                                    </p>
                                    <p className="mt-2 break-all text-sm text-slate-200">
                                      {event.timestamp}
                                    </p>
                                  </div>
                                </div>
                              </td>
                            </tr>
                          )}
                        </Fragment>
                      )
                    })}

                    {!telemetryLoading && telemetryEvents.length === 0 && (
                      <tr>
                        <td colSpan={7} className="px-5 py-12 text-center text-slate-500">
                          No telemetry records match these filters.
                        </td>
                      </tr>
                    )}

                    {telemetryLoading && (
                      <tr>
                        <td colSpan={7} className="px-5 py-6 text-center text-slate-500">
                          Loading telemetry records...
                        </td>
                      </tr>
                    )}
                  </tbody>
                </table>
              </div>

              <div className="flex flex-col justify-between gap-3 border-t border-white/[0.07] px-5 py-4 sm:flex-row sm:items-center">
                <p className="text-[11px] text-slate-500">
                  Showing {telemetryTotal === 0 ? 0 : telemetryPage * 10 + 1}
                  {' – '}
                  {Math.min((telemetryPage + 1) * 10, telemetryTotal)}
                  {' of '}
                  {telemetryTotal.toLocaleString()} matching records
                </p>

                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    disabled={telemetryPage === 0 || telemetryLoading}
                    onClick={() => {
                      setTelemetryPage((page) => Math.max(0, page - 1))
                      setExpandedTelemetry(null)
                    }}
                    className="rounded-lg border border-white/10 px-3 py-2 text-xs text-slate-300 transition hover:border-emerald-400/30 disabled:cursor-not-allowed disabled:opacity-30"
                  >
                    Previous
                  </button>

                  <span className="px-2 text-xs tabular-nums text-slate-500">
                    Page {telemetryPage + 1} of {Math.max(1, Math.ceil(telemetryTotal / 10))}
                  </span>

                  <button
                    type="button"
                    disabled={(telemetryPage + 1) * 10 >= telemetryTotal || telemetryLoading}
                    onClick={() => {
                      setTelemetryPage((page) => page + 1)
                      setExpandedTelemetry(null)
                    }}
                    className="rounded-lg border border-white/10 px-3 py-2 text-xs text-slate-300 transition hover:border-emerald-400/30 disabled:cursor-not-allowed disabled:opacity-30"
                  >
                    Next
                  </button>
                </div>
              </div>
            </div>


            <p className="text-[10px] text-slate-600">
              Rates are calculated using Prometheus rate() over a 1-minute window.
              Other responses include non-2xx status codes.
            </p>
          </section>



          <section id="anomalies" className="overflow-hidden rounded-2xl border border-white/[0.07] bg-[#101917] scroll-mt-24">
            <div className="flex flex-col justify-between gap-4 border-b border-white/[0.07] p-5 sm:flex-row sm:items-center">
              <div className="flex flex-wrap gap-2">
                {[
                  { label: 'All', value: 'all' },
                  { label: 'Anomalies', value: 'anomaly' },
                  { label: 'Normal', value: 'normal' },
                ].map((filter) => (
                  <button
                    key={filter.value}
                    // onClick={() => setAssessmentFilter(
                    //   filter.value as 'all' | 'anomaly' | 'normal'
                    // )}
                    onClick={() => {
                      setAssessmentFilter(
                        filter.value as 'all' | 'anomaly' | 'normal'
                      )
                      setAssessmentPage(0)
                      setExpandedAssessment(null)
                    }}
                    className={`rounded-lg px-3 py-2 text-xs transition ${
                      assessmentFilter === filter.value
                        ? 'bg-emerald-400/15 text-emerald-300'
                        : 'bg-white/[0.03] text-slate-400 hover:bg-white/[0.07]'
                    }`}
                  >
                    {filter.label}
                  </button>
                ))}
              </div>
              <div>
                <h3 className="font-semibold">Recent AI assessments</h3>
                <p className="mt-1 text-xs text-slate-500">Latest intelligence engine results</p>
              </div>
              <select
                value={assessmentServiceFilter}
                onChange={(event) => {
                  setAssessmentServiceFilter(event.target.value)
                  setAssessmentPage(0)
                  setExpandedAssessment(null)
                }}
                className="rounded-xl border border-white/10 bg-[#0b1211] px-3 py-2.5 text-xs text-slate-300 outline-none focus:border-emerald-400/40"
              >
                <option value="all">All services</option>
                <option value="auth-service">Auth Service</option>
                <option value="payment-service">Payment Service</option>
                <option value="database-service">Database Service</option>
                <option value="order-service">Order Service</option>
              </select>

              <select
                value={assessmentScenarioFilter}
                onChange={(event) => {
                  setAssessmentScenarioFilter(event.target.value)
                  setAssessmentPage(0)
                  setExpandedAssessment(null)
                }}
                className="rounded-xl border border-white/10 bg-[#0b1211] px-3 py-2.5 text-xs text-slate-300 outline-none focus:border-emerald-400/40"
              >
                <option value="all">All scenarios</option>
                <option value="normal">Normal</option>
                <option value="database_saturation">Database Saturation</option>
                <option value="database_failure">Database Failure</option>
                <option value="payment_latency">Payment Latency</option>
                <option value="auth_cpu_spike">Auth CPU Spike</option>
                <option value="network_degradation">Network Degradation</option>
              </select>

              <div className="relative">
                <Search size={15} className="absolute left-3 top-1/2 -translate-y-1/2 text-slate-500" />
                <input
                  value={search}
                  // onChange={(event) => setSearch(event.target.value)}
                  onChange={(event) => {
                    setSearch(event.target.value)
                    setAssessmentPage(0)
                    setExpandedAssessment(null)
                  }}
                  placeholder="Search service or scenario..."
                  className="w-full rounded-xl border border-white/10 bg-[#0b1211] py-2.5 pl-9 pr-3 text-xs outline-none transition placeholder:text-slate-600 focus:border-emerald-400/40 sm:w-64"
                />
              </div>
            </div>
            {assessmentError && (
              <div className="m-5 rounded-xl border border-amber-400/20 bg-amber-400/[0.06] p-3 text-xs text-amber-300">
                {assessmentError}
              </div>
            )}

            {assessmentLoading && (
              <p className="px-5 py-3 text-xs text-slate-500">
                Refreshing assessments...
              </p>
            )}
            <div className="overflow-x-auto">
              <table className="w-full min-w-[700px] text-left text-xs">
                <thead className="bg-white/[0.02] text-[10px] uppercase tracking-wider text-slate-500">
                  <tr>
                    <th className="px-5 py-4 font-medium">Service</th>
                    <th className="px-5 py-4 font-medium">Assessment</th>
                    <th className="px-5 py-4 font-medium">Predicted scenario</th>
                    <th className="px-5 py-4 font-medium">Confidence</th>
                    <th className="px-5 py-4 font-medium">Time</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/[0.05]">
                {filteredResults.map((item, index) => {
                  const rowKey = `${item.timestamp}-${index}`
                  const isExpanded = expandedAssessment === rowKey

                  return (
                    <Fragment key={rowKey}>
                      <tr className="transition hover:bg-white/[0.02]">
                        <td className="px-5 py-4 font-medium text-slate-300">
                          <button
                            type="button"
                            onClick={() =>
                              setExpandedAssessment(isExpanded ? null : rowKey)
                            }
                            aria-expanded={isExpanded}
                            className="flex items-center gap-2 text-left hover:text-emerald-300"
                          >
                            <ChevronDown
                              size={14}
                              className={`transition-transform ${
                                isExpanded ? 'rotate-180 text-emerald-300' : ''
                              }`}
                            />
                            {item.service_name ?? 'Unknown service'}
                          </button>
                        </td>

                        <td className="px-5 py-4">
                          <span
                            className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-[10px] ${
                              item.is_anomaly
                                ? 'bg-amber-400/10 text-amber-300'
                                : 'bg-emerald-400/10 text-emerald-300'
                            }`}
                          >
                            {item.is_anomaly
                              ? <AlertTriangle size={12} />
                              : <CheckCircle2 size={12} />}
                            {item.is_anomaly ? 'Anomaly' : 'Normal'}
                          </span>
                        </td>

                        <td className="px-5 py-4 text-slate-400">
                          {(item.predicted_scenario ?? '—').replaceAll('_', ' ')}
                        </td>

                        <td className="px-5 py-4 text-slate-300">
                          {typeof item.classification_confidence === 'number'
                            ? `${(item.classification_confidence * 100).toFixed(1)}%`
                            : '—'}
                        </td>

                        <td className="px-5 py-4 text-slate-500">
                          {formatTime(item.timestamp)}
                        </td>
                      </tr>

                      {isExpanded && (
                        <tr className="bg-emerald-400/[0.025]">
                          <td colSpan={5} className="px-5 py-5">
                            <div className="grid gap-5 sm:grid-cols-3">
                              <div>
                                <p className="text-[10px] uppercase tracking-wider text-slate-500">
                                  Assessment
                                </p>
                                <p className="mt-2 text-sm font-medium text-slate-200">
                                  {item.assessment ?? (item.is_anomaly ? 'Anomaly detected' : 'Normal assessment')}
                                </p>
                              </div>

                              <div>
                                <p className="text-[10px] uppercase tracking-wider text-slate-500">
                                  Isolation Forest anomaly score
                                </p>
                                <p className="mt-2 text-sm font-medium text-slate-200">
                                  {typeof item.anomaly_score === 'number'
                                    ? item.anomaly_score.toFixed(5)
                                    : '—'}
                                </p>
                              </div>

                              <div>
                                <p className="text-[10px] uppercase tracking-wider text-slate-500">
                                  Confidence level
                                </p>
                                <p className="mt-2 text-sm font-medium capitalize text-slate-200">
                                  {item.confidence_level ?? '—'}
                                </p>
                              </div>

                              <div className="sm:col-span-3">
                                <p className="text-[10px] uppercase tracking-wider text-slate-500">
                                  Model interpretation
                                </p>
                                <p className="mt-2 text-sm leading-6 text-slate-300">
                                  {item.interpretation ?? 'No interpretation available for this assessment.'}
                                </p>
                              </div>

                              <div className="sm:col-span-3">
                                <p className="text-[10px] text-slate-600">
                                  The anomaly score is a model output, not a probability.
                                  Classification confidence is not a calibrated probability.
                                </p>
                              </div>
                            </div>
                          </td>
                        </tr>
                      )}
                    </Fragment>
                  )
                })}

                  {!filteredResults.length && (
                    <tr>
                      <td colSpan={5} className="px-5 py-12 text-center text-slate-500">
                        {data.loading ? 'Loading assessments...' : 'No matching assessments found'}
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
            {/* <div className="border-t border-white/[0.07] px-5 py-3 text-[10px] text-slate-500">
              Showing {Math.min(filteredResults.length, 8)} of {filteredResults.length} loaded assessments
            </div> */}
            <div className="flex flex-col justify-between gap-3 border-t border-white/[0.07] px-5 py-4 sm:flex-row sm:items-center">
              <p className="text-[11px] text-slate-500">
                Showing {assessmentTotal === 0 ? 0 : assessmentPage * 10 + 1}
                {' – '}
                {Math.min((assessmentPage + 1) * 10, assessmentTotal)}
                {' of '}
                {assessmentTotal.toLocaleString()} matching assessments
              </p>

              <div className="flex items-center gap-2">
                <button
                  type="button"
                  disabled={assessmentPage === 0 || assessmentLoading}
                  onClick={() => {
                    setAssessmentPage((page) => Math.max(0, page - 1))
                    setExpandedAssessment(null)
                  }}
                  className="rounded-lg border border-white/10 px-3 py-2 text-xs text-slate-300 hover:border-emerald-400/30 disabled:cursor-not-allowed disabled:opacity-30"
                >
                  Previous
                </button>

                <span className="px-2 text-xs tabular-nums text-slate-500">
                  Page {assessmentPage + 1} of{' '}
                  {Math.max(1, Math.ceil(assessmentTotal / 10))}
                </span>

                <button
                  type="button"
                  disabled={
                    (assessmentPage + 1) * 10 >= assessmentTotal ||
                    assessmentLoading
                  }
                  onClick={() => {
                    setAssessmentPage((page) => page + 1)
                    setExpandedAssessment(null)
                  }}
                  className="rounded-lg border border-white/10 px-3 py-2 text-xs text-slate-300 hover:border-emerald-400/30 disabled:cursor-not-allowed disabled:opacity-30"
                >
                  Next
                </button>
              </div>
            </div>

          </section>



          <section id="intelligence" className="grid gap-5 xl:grid-cols-3 scroll-mt-24">
            <div className="rounded-2xl border border-white/[0.07] bg-[#101917] p-5 xl:col-span-2">
              <div className="mb-6 flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h3 className="font-semibold">Intelligence activity</h3>
                  <p className="mt-1 text-xs text-slate-500">Recent anomaly assessments</p>
                </div>
                <div className="flex items-center gap-4 text-[11px] text-slate-400">
                  <span className="flex items-center gap-2"><i className="h-2 w-2 rounded-full bg-emerald-400" /> Normal</span>
                  <span className="flex items-center gap-2"><i className="h-2 w-2 rounded-full bg-amber-400" /> Anomaly</span>
                </div>
              </div>
              <div className="h-64">
                {chartData.length ? (
                  <ResponsiveContainer width="100%" height="100%">
                    <AreaChart data={chartData}>
                      <defs>
                        <linearGradient id="confidenceFill" x1="0" y1="0" x2="0" y2="1">
                          <stop offset="0%" stopColor="#34d399" stopOpacity={0.25} />
                          <stop offset="95%" stopColor="#34d399" stopOpacity={0} />
                        </linearGradient>
                      </defs>
                      <CartesianGrid stroke="#ffffff0c" vertical={false} />
                      <XAxis dataKey="index" stroke="#64748b" tickLine={false} axisLine={false} />
                      <YAxis domain={[0, 100]} stroke="#64748b" tickLine={false} axisLine={false} />
                      <Tooltip
                        contentStyle={{ background: '#101917', border: '1px solid #ffffff18', borderRadius: 12, color: '#e2e8f0' }}
                        labelStyle={{ color: '#94a3b8' }}
                        formatter={(value) => [`${Number(value).toFixed(1)}%`, 'Classification confidence']}
                      />
                      <Area type="monotone" dataKey="confidence" stroke="#34d399" strokeWidth={2} fill="url(#confidenceFill)" />
                    </AreaChart>
                  </ResponsiveContainer>
                ) : (
                  <div className="flex h-full flex-col items-center justify-center text-center">
                    <Activity size={28} className="text-slate-600" />
                    <p className="mt-3 text-sm text-slate-400">No intelligence history available</p>
                    <p className="mt-1 text-xs text-slate-600">Ingest telemetry to populate this chart</p>
                  </div>
                )}
              </div>
              <p className="mt-2 text-[10px] text-slate-600">Confidence is the model's classification score, not a calibrated probability.</p>
            </div>


            <div className="rounded-2xl border border-white/[0.07] bg-[#101917] p-5">
              <h3 className="font-semibold">Service environment</h3>
              <p className="mt-1 text-xs text-slate-500">
                Live Prometheus monitoring
              </p>

                <div className="mt-5 space-y-4">
                  {serviceMetricsError ? (
                    <div className="rounded-xl border border-amber-400/20 bg-amber-400/[0.06] p-3 text-xs text-amber-300">
                      {serviceMetricsError}
                    </div>
                  ) : serviceMetrics.map((service) => (
                  <div
                    key={service.name}
                    className="border-b border-white/[0.05] pb-4 last:border-0"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <div className="flex items-center gap-3">
                        <div className="rounded-lg bg-white/[0.04] p-2 text-slate-400">
                          <Server size={16} />
                        </div>
                        <span className="text-xs text-slate-300">
                          {service.name}
                        </span>
                      </div>

                      <span
                        className={`flex items-center gap-1.5 text-[10px] ${
                          service.up ? 'text-emerald-400' : 'text-red-400'
                        }`}
                      >
                        <span
                          className={`h-1.5 w-1.5 rounded-full ${
                            service.up ? 'bg-emerald-400' : 'bg-red-400'
                          }`}
                        />
                        {service.up ? 'UP' : 'DOWN'}
                      </span>
                    </div>

                    <div className="mt-3 grid grid-cols-2 gap-3 pl-11">
                      <div>
                        <p className="text-[10px] text-slate-500">Total requests</p>
                        <p className="mt-1 text-sm font-semibold text-slate-200">
                          {formatNumber(service.requests)}
                        </p>
                      </div>

                      <div>
                        <p className="text-[10px] text-slate-500">HTTP 5xx</p>
                        <p className={`mt-1 text-sm font-semibold ${
                          service.errors > 0 ? 'text-amber-300' : 'text-emerald-300'
                        }`}>
                          {formatNumber(service.errors)}
                        </p>
                      </div>
                    </div>
                  </div>
                ))}
              </div>

              <p className="mt-3 text-[10px] text-slate-600">
                Availability from Prometheus target health. Request and error
                counts are cumulative counters.
              </p>
            </div>

          </section>


          <section className="rounded-2xl border border-white/[0.07] bg-[#101917] p-5">
            <div className="mb-5">
              <h3 className="font-semibold">Predicted scenario distribution</h3>
              <p className="mt-1 text-xs text-slate-500">
                ML classification counts across loaded assessments
              </p>
            </div>

            {scenarioData.length > 0 ? (
              <div className="space-y-4">
                {scenarioData.map((item) => {
                  const percentage =
                    (item.count / data.results.length) * 100

                  return (
                    <div key={item.scenario}>
                      <div className="mb-2 flex items-center justify-between gap-3 text-xs">
                        <span className="text-slate-300">
                          {item.scenario.replaceAll('_', ' ')}
                        </span>
                        <span className="text-slate-400">
                          {item.count} ({percentage.toFixed(1)}%)
                        </span>
                      </div>

                      <div className="h-2 overflow-hidden rounded-full bg-white/[0.06]">
                        <div
                          className="h-full rounded-full bg-emerald-400"
                          style={{ width: `${percentage}%` }}
                        />
                      </div>
                    </div>
                  )
                })}
              </div>
            ) : (
              <p className="py-8 text-center text-sm text-slate-500">
                No scenario predictions available yet
              </p>
            )}

            <p className="mt-5 text-[10px] text-slate-600">
              Distribution is based on the latest loaded intelligence results,
              not the complete historical dataset.
            </p>
          </section>


          <section id="shadow" className="scroll-mt-24 space-y-5">
            <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
              <div>
                <div className="mb-2 inline-flex items-center gap-2 rounded-full border border-violet-400/15 bg-violet-400/[0.06] px-3 py-1 text-[10px] font-semibold tracking-wider text-violet-300">
                  <GitCompareArrows size={12} /> CANDIDATE MODEL OBSERVABILITY
                </div>
                <h3 className="text-xl font-semibold">Shadow Model Monitoring</h3>
                <p className="mt-1 max-w-2xl text-xs leading-5 text-slate-500">
                  Compare Task 60 candidate predictions with the deployed production models. Shadow outputs are stored separately and never drive production alerts.
                </p>
              </div>
              <button
                type="button"
                onClick={() => setShadowRefreshToken((value) => value + 1)}
                disabled={shadowLoading}
                className="inline-flex items-center justify-center gap-2 rounded-xl border border-violet-400/20 bg-violet-400/[0.06] px-4 py-2.5 text-xs font-semibold text-violet-200 transition hover:bg-violet-400/10 disabled:opacity-50"
              >
                <RefreshCw size={14} className={shadowLoading ? 'animate-spin' : ''} />
                Refresh shadow data
              </button>
            </div>

            {shadowError && (
              <div className="flex items-center gap-3 rounded-xl border border-amber-400/20 bg-amber-400/[0.06] p-4 text-xs text-amber-300">
                <AlertTriangle size={16} /> {shadowError}
              </div>
            )}

            <div className={`flex flex-col justify-between gap-4 rounded-2xl border p-5 md:flex-row md:items-center ${shadowStatus?.ready ? 'border-emerald-400/20 bg-emerald-400/[0.045]' : 'border-amber-400/20 bg-amber-400/[0.045]'}`}>
              <div className="flex items-start gap-3">
                <div className={`rounded-xl p-3 ${shadowStatus?.ready ? 'bg-emerald-400/10 text-emerald-300' : 'bg-amber-400/10 text-amber-300'}`}>
                  <BrainCircuit size={21} />
                </div>
                <div>
                  <div className="flex flex-wrap items-center gap-2">
                    <h4 className="text-sm font-semibold text-slate-100">Candidate inference engine</h4>
                    <span className={`rounded-full px-2.5 py-1 text-[9px] font-semibold uppercase tracking-wider ${shadowStatus?.ready ? 'bg-emerald-400/10 text-emerald-300' : 'bg-amber-400/10 text-amber-300'}`}>
                      {shadowStatus?.ready ? 'Ready' : shadowStatus?.enabled ? 'Unavailable' : 'Disabled'}
                    </span>
                  </div>
                  <p className="mt-1 text-xs text-slate-400">
                    {shadowStatus?.ready
                      ? 'Both Task 60 candidate artifacts are loaded and available for shadow inference.'
                      : shadowStatus?.error ?? shadowStatus?.message ?? 'Waiting for shadow status from the TraceGuard API.'}
                  </p>
                  <p className="mt-2 text-[10px] text-slate-500">
                    Production decisions modified: <span className={shadowStatus?.production_decisions_modified === false ? 'text-emerald-300' : 'text-amber-300'}>{shadowStatus?.production_decisions_modified === false ? 'No' : shadowStatus?.production_decisions_modified === true ? 'Yes' : 'Not reported'}</span>
                  </p>
                </div>
              </div>
              <div className="grid gap-2 text-[10px] text-slate-400 sm:min-w-[340px]">
                <div className="flex items-center justify-between gap-4 rounded-lg border border-white/[0.06] bg-black/10 px-3 py-2">
                  <span className="text-slate-500">Classifier</span>
                  <span className="max-w-[230px] truncate font-mono text-slate-300" title={shadowStatus?.classifier_artifact}>{shadowStatus?.classifier_artifact ?? '—'}</span>
                </div>
                <div className="flex items-center justify-between gap-4 rounded-lg border border-white/[0.06] bg-black/10 px-3 py-2">
                  <span className="text-slate-500">Anomaly detector</span>
                  <span className="max-w-[230px] truncate font-mono text-slate-300" title={shadowStatus?.anomaly_artifact}>{shadowStatus?.anomaly_artifact ?? '—'}</span>
                </div>
                <div className="flex items-center justify-between gap-4 rounded-lg border border-white/[0.06] bg-black/10 px-3 py-2">
                  <span className="text-slate-500">Anomaly threshold</span>
                  <span className="font-mono text-slate-300">{typeof shadowStatus?.anomaly_threshold === 'number' ? shadowStatus.anomaly_threshold.toFixed(6) : '—'}</span>
                </div>
              </div>
            </div>

            <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
              {[
                { label: 'Shadow Inferences', value: shadowStats?.total_records, note: 'All persisted candidate runs', icon: Database, tint: 'text-violet-300', surface: 'bg-violet-300/10' },
                { label: 'Successful Runs', value: shadowStats?.successful, note: `${shadowSuccessRate.toFixed(1)}% overall success rate`, icon: CheckCircle2, tint: 'text-emerald-300', surface: 'bg-emerald-300/10' },
                { label: 'Failed Runs', value: shadowStats?.failed, note: 'Failure-isolated from production', icon: CircleX, tint: 'text-rose-300', surface: 'bg-rose-300/10' },
                { label: 'Average Runtime', value: typeof shadowStats?.average_duration_ms === 'number' ? `${shadowStats.average_duration_ms.toFixed(1)} ms` : '—', note: 'End-to-end candidate inference', icon: Clock3, tint: 'text-sky-300', surface: 'bg-sky-300/10' },
              ].map((metric) => (
                <div key={metric.label} className="rounded-2xl border border-white/[0.07] bg-[#101917] p-5">
                  <div className="flex items-center justify-between">
                    <p className="text-xs text-slate-400">{metric.label}</p>
                    <div className={`rounded-xl p-2.5 ${metric.surface} ${metric.tint}`}><metric.icon size={18} /></div>
                  </div>
                  <p className="mt-5 text-2xl font-semibold tracking-tight tabular-nums">
                    {shadowLoading && !shadowStats ? '...' : metric.value ?? '—'}
                  </p>
                  <p className="mt-2 text-[11px] text-slate-500">{metric.note}</p>
                </div>
              ))}
            </div>

            <div className="grid gap-5 xl:grid-cols-[1.1fr_0.9fr]">
              <div className="rounded-2xl border border-white/[0.07] bg-[#101917] p-5">
                <div className="mb-5 flex items-center justify-between gap-3">
                  <div>
                    <h4 className="font-semibold">Production vs shadow alignment</h4>
                    <p className="mt-1 text-xs text-slate-500">Comparison across the currently loaded successful records</p>
                  </div>
                  <GitCompareArrows size={18} className="text-violet-300" />
                </div>
                <div className="grid grid-cols-2 gap-3">
                  <div className="rounded-xl border border-white/[0.06] bg-black/10 p-4">
                    <p className="text-[10px] uppercase tracking-wider text-slate-500">Loaded comparisons</p>
                    <p className="mt-2 text-2xl font-semibold tabular-nums text-slate-100">{shadowDerived.successfulCount}</p>
                  </div>
                  <div className="rounded-xl border border-white/[0.06] bg-black/10 p-4">
                    <p className="text-[10px] uppercase tracking-wider text-slate-500">Prediction disagreements</p>
                    <p className="mt-2 text-2xl font-semibold tabular-nums text-amber-300">{shadowDerived.disagreements}</p>
                  </div>
                </div>
                <div className="mt-4 flex items-center justify-between gap-3 rounded-xl border border-white/[0.06] bg-black/10 px-4 py-3">
                  <div>
                    <p className="text-xs font-medium text-slate-300">Shadow anomalies</p>
                    <p className="mt-1 text-[10px] text-slate-500">Among loaded successful candidate inferences</p>
                  </div>
                  <span className="text-xl font-semibold tabular-nums text-amber-300">{shadowDerived.anomalyCount}</span>
                </div>
                <p className="mt-4 text-[10px] leading-5 text-slate-600">
                  A disagreement is a difference in either predicted scenario or anomaly flag. This is model comparison, not a ground-truth accuracy measure.
                </p>
              </div>

              <div className="rounded-2xl border border-white/[0.07] bg-[#101917] p-5">
                <div className="mb-5 flex items-center justify-between gap-3">
                  <div>
                    <h4 className="font-semibold">Shadow scenario distribution</h4>
                    <p className="mt-1 text-xs text-slate-500">Latest loaded successful candidate predictions</p>
                  </div>
                  <Activity size={18} className="text-emerald-300" />
                </div>
                {shadowDerived.scenarios.length > 0 ? (
                  <div className="space-y-4">
                    {shadowDerived.scenarios.map((item) => {
                      const percentage = shadowDerived.successfulCount > 0
                        ? (item.count / shadowDerived.successfulCount) * 100
                        : 0
                      return (
                        <div key={item.scenario}>
                          <div className="mb-2 flex items-center justify-between gap-3 text-xs">
                            <span className="capitalize text-slate-300">{item.scenario.replaceAll('_', ' ')}</span>
                            <span className="tabular-nums text-slate-500">{item.count} · {percentage.toFixed(1)}%</span>
                          </div>
                          <div className="h-2 overflow-hidden rounded-full bg-white/[0.06]">
                            <div className="h-full rounded-full bg-violet-400" style={{ width: `${percentage}%` }} />
                          </div>
                        </div>
                      )
                    })}
                  </div>
                ) : (
                  <div className="flex min-h-32 items-center justify-center text-center text-xs text-slate-500">No successful shadow predictions in the current filter.</div>
                )}
              </div>
            </div>

            <div className="overflow-hidden rounded-2xl border border-white/[0.07] bg-[#101917]">
              <div className="flex flex-col justify-between gap-4 border-b border-white/[0.07] p-5 lg:flex-row lg:items-center">
                <div>
                  <h4 className="font-semibold">Shadow inference history</h4>
                  <p className="mt-1 text-xs text-slate-500">Persistent records returned by the Task 62 shadow API · {shadowTotal.toLocaleString()} matching records</p>
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <select
                    value={shadowServiceFilter}
                    onChange={(event) => setShadowServiceFilter(event.target.value)}
                    className="rounded-xl border border-white/10 bg-[#0b1211] px-3 py-2.5 text-xs text-slate-300 outline-none focus:border-violet-400/40"
                    aria-label="Filter shadow records by service"
                  >
                    <option value="all">All services</option>
                    <option value="auth-service">Auth Service</option>
                    <option value="payment-service">Payment Service</option>
                    <option value="database-service">Database Service</option>
                    <option value="order-service">Order Service</option>
                  </select>
                  <select
                    value={shadowOutcomeFilter}
                    onChange={(event) => setShadowOutcomeFilter(event.target.value as 'all' | 'success' | 'error')}
                    className="rounded-xl border border-white/10 bg-[#0b1211] px-3 py-2.5 text-xs text-slate-300 outline-none focus:border-violet-400/40"
                    aria-label="Filter shadow inference status"
                  >
                    <option value="all">All outcomes</option>
                    <option value="success">Successful</option>
                    <option value="error">Failed</option>
                  </select>
                  <label className="inline-flex items-center gap-2 rounded-xl border border-white/10 bg-[#0b1211] px-3 py-2.5 text-xs text-slate-400">
                    <input
                      type="checkbox"
                      checked={shadowAnomalyOnly}
                      onChange={(event) => setShadowAnomalyOnly(event.target.checked)}
                      className="accent-violet-400"
                    />
                    Anomalies only
                  </label>
                </div>
              </div>

              {shadowLoading && <p className="px-5 py-3 text-xs text-slate-500">Refreshing shadow records...</p>}
              <div className="overflow-x-auto">
                <table className="w-full min-w-[1050px] text-left text-xs">
                  <thead className="bg-white/[0.02] text-[10px] uppercase tracking-wider text-slate-500">
                    <tr>
                      <th className="px-5 py-4 font-medium">Service</th>
                      <th className="px-5 py-4 font-medium">Production prediction</th>
                      <th className="px-5 py-4 font-medium">Shadow prediction</th>
                      <th className="px-5 py-4 font-medium">Comparison</th>
                      <th className="px-5 py-4 font-medium">Shadow anomaly</th>
                      <th className="px-5 py-4 font-medium">Confidence</th>
                      <th className="px-5 py-4 font-medium">Runtime</th>
                      <th className="px-5 py-4 font-medium">Recorded</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-white/[0.05]">
                    {shadowResults.map((record) => {
                      const scenarioMatches = record.production.predicted_scenario === record.shadow.predicted_scenario
                      const anomalyMatches = record.production.is_anomaly === record.shadow.is_anomaly
                      const aligned = scenarioMatches && anomalyMatches
                      return (
                        <tr key={record.id} className="transition hover:bg-white/[0.02]">
                          <td className="px-5 py-4">
                            <p className="font-medium text-slate-200">{record.telemetry.service_name ?? 'Unknown service'}</p>
                            <p className="mt-1 text-[10px] text-slate-600">#{record.id} · {record.status}</p>
                          </td>
                          <td className="px-5 py-4 capitalize text-slate-400">{(record.production.predicted_scenario ?? '—').replaceAll('_', ' ')}</td>
                          <td className="px-5 py-4 capitalize text-violet-200">{(record.shadow.predicted_scenario ?? (record.status === 'error' ? 'Inference failed' : '—')).replaceAll('_', ' ')}</td>
                          <td className="px-5 py-4">
                            {record.status === 'success' ? (
                              <span className={`rounded-full px-2.5 py-1 text-[10px] ${aligned ? 'bg-emerald-400/10 text-emerald-300' : 'bg-amber-400/10 text-amber-300'}`}>
                                {aligned ? 'Aligned' : 'Different'}
                              </span>
                            ) : (
                              <span className="rounded-full bg-rose-400/10 px-2.5 py-1 text-[10px] text-rose-300">Failed</span>
                            )}
                          </td>
                          <td className="px-5 py-4">
                            {record.shadow.is_anomaly === true ? (
                              <span className="inline-flex items-center gap-1.5 text-amber-300"><AlertTriangle size={12} /> Anomaly</span>
                            ) : record.shadow.is_anomaly === false ? (
                              <span className="inline-flex items-center gap-1.5 text-emerald-300"><ShieldCheck size={12} /> Normal</span>
                            ) : '—'}
                          </td>
                          <td className="px-5 py-4 tabular-nums text-slate-300">
                            {typeof record.shadow.classification_confidence === 'number' ? `${(record.shadow.classification_confidence * 100).toFixed(1)}%` : '—'}
                          </td>
                          <td className="px-5 py-4 tabular-nums text-slate-400">
                            {typeof record.timings_ms?.service_total === 'number'
                              ? `${record.timings_ms.service_total.toFixed(1)} ms`
                              : typeof record.shadow.timings_ms?.total === 'number'
                                ? `${record.shadow.timings_ms.total.toFixed(1)} ms`
                                : '—'}
                          </td>
                          <td className="px-5 py-4 text-slate-500">{formatTime(record.created_at)}</td>
                        </tr>
                      )
                    })}
                    {!shadowResults.length && (
                      <tr>
                        <td colSpan={8} className="px-5 py-12 text-center text-slate-500">
                          {shadowLoading ? 'Loading shadow inference history...' : 'No shadow inference records match these filters.'}
                        </td>
                      </tr>
                    )}
                  </tbody>
                </table>
              </div>
              <div className="flex flex-col justify-between gap-2 border-t border-white/[0.07] px-5 py-4 sm:flex-row sm:items-center">
                <p className="text-[10px] text-slate-500">Last successful inference: {formatTime(shadowStats?.last_success_at ?? undefined)}</p>
                <p className="text-[10px] text-slate-600">Showing up to 50 newest records. Filters are applied by the API.</p>
              </div>
            </div>

            <p className="text-[10px] leading-5 text-slate-600">
              Interpretation: prediction differences help identify candidate-model behaviour for review. Classifier confidence is a model score, not a calibrated probability; anomaly scores are not probabilities. Synthetic replay observations are not production accuracy claims.
            </p>
          </section>

          <section id="snapshot-monitor" className="scroll-mt-24 space-y-5">
            <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
              <div>
                <div className="mb-2 inline-flex items-center gap-2 rounded-full border border-cyan-400/15 bg-cyan-400/[0.06] px-3 py-1 text-[10px] font-semibold tracking-wider text-cyan-300">
                  <Database size={12} /> CROSS-SERVICE SHADOW OPERATIONS
                </div>
                <h3 className="text-xl font-semibold">Snapshot Shadow Monitor</h3>
                <p className="mt-1 max-w-2xl text-xs leading-5 text-slate-500">
                  Operational view of Task 72–77 correlated snapshot inference. These candidate predictions remain isolated from production decisions.
                </p>
              </div>
              <button
                type="button"
                onClick={() => setSnapshotRefreshToken((value) => value + 1)}
                disabled={snapshotLoading}
                className="inline-flex items-center justify-center gap-2 rounded-xl border border-cyan-400/20 bg-cyan-400/[0.06] px-4 py-2.5 text-xs font-semibold text-cyan-200 transition hover:bg-cyan-400/10 disabled:opacity-50"
              >
                <RefreshCw size={14} className={snapshotLoading ? 'animate-spin' : ''} />
                Refresh snapshots
              </button>
            </div>

            {snapshotError && (
              <div className="flex items-start gap-3 rounded-xl border border-amber-400/20 bg-amber-400/[0.06] p-4 text-xs text-amber-300">
                <AlertTriangle size={16} className="mt-0.5 shrink-0" />
                <div>
                  <p className="font-semibold">Snapshot monitoring data unavailable</p>
                  <p className="mt-1 text-amber-200/70">{snapshotError}</p>
                </div>
              </div>
            )}

            <div className={`flex flex-col justify-between gap-4 rounded-2xl border p-5 md:flex-row md:items-center ${snapshotStatus?.ready ? 'border-emerald-400/20 bg-emerald-400/[0.045]' : 'border-amber-400/20 bg-amber-400/[0.045]'}`}>
              <div className="flex items-start gap-3">
                <div className={`rounded-xl p-3 ${snapshotStatus?.ready ? 'bg-emerald-400/10 text-emerald-300' : 'bg-amber-400/10 text-amber-300'}`}>
                  {snapshotStatus?.ready ? <CheckCircle2 size={20} /> : <AlertTriangle size={20} />}
                </div>
                <div>
                  <div className="flex flex-wrap items-center gap-2">
                    <h4 className="font-semibold">Resilient cross-service candidate</h4>
                    <span className={`rounded-full px-2.5 py-1 text-[9px] font-semibold uppercase tracking-wider ${snapshotStatus?.ready ? 'bg-emerald-400/10 text-emerald-300' : 'bg-amber-400/10 text-amber-300'}`}>
                      {snapshotStatus?.ready ? 'Ready' : snapshotStatus?.enabled ? 'Unavailable' : 'Disabled'}
                    </span>
                  </div>
                  <p className="mt-1 text-xs text-slate-500">
                    {snapshotStatus?.ready
                      ? 'Task 69 resilient cross-service candidate is loaded for bounded snapshot inference.'
                      : snapshotStatus?.error ?? snapshotStatus?.message ?? 'Waiting for snapshot shadow status.'}
                  </p>
                  <p className="mt-2 text-[10px] text-slate-600">
                    Production decisions modified: <span className={snapshotStatus?.production_decisions_modified === false ? 'text-emerald-300' : 'text-amber-300'}>{snapshotStatus?.production_decisions_modified === false ? 'No' : snapshotStatus?.production_decisions_modified === true ? 'Yes' : 'Not reported'}</span>
                  </p>
                </div>
              </div>
              <div className="grid grid-cols-2 gap-x-6 gap-y-3 text-xs sm:min-w-[330px]">
                <div>
                  <p className="text-[10px] uppercase tracking-wider text-slate-600">Minimum services</p>
                  <p className="mt-1 font-semibold text-slate-200">{snapshotStatus?.minimum_services ?? '—'} / {snapshotStatus?.maximum_services ?? '—'}</p>
                </div>
                <div>
                  <p className="text-[10px] uppercase tracking-wider text-slate-600">Max timestamp span</p>
                  <p className="mt-1 font-semibold text-slate-200">{typeof snapshotStatus?.maximum_timestamp_skew_seconds === 'number' ? `${snapshotStatus.maximum_timestamp_skew_seconds.toFixed(2)} s` : '—'}</p>
                </div>
                <div className="col-span-2 min-w-0">
                  <p className="text-[10px] uppercase tracking-wider text-slate-600">Candidate artifact</p>
                  <p className="mt-1 truncate font-mono text-[10px] text-cyan-200" title={snapshotStatus?.classifier_artifact}>{snapshotStatus?.classifier_artifact ?? '—'}</p>
                </div>
                <div className="col-span-2 min-w-0">
                  <p className="text-[10px] uppercase tracking-wider text-slate-600">Idempotency</p>
                  <p className="mt-1 truncate font-mono text-[10px] text-slate-300">{snapshotStatus?.idempotency ?? 'Not reported'}</p>
                </div>
              </div>
            </div>

            <div className="overflow-hidden rounded-2xl border border-cyan-400/15 bg-[#101917]">
              <div className="flex flex-col justify-between gap-3 border-b border-white/[0.07] p-5 lg:flex-row lg:items-center">
                <div>
                  <div className="mb-2 inline-flex items-center gap-2 rounded-full border border-cyan-400/15 bg-cyan-400/[0.06] px-3 py-1 text-[10px] font-semibold tracking-wider text-cyan-300">
                    <GitBranch size={12} /> CORRELATED SHADOW EPISODES
                  </div>
                  <h4 className="font-semibold">Alert correlation & noise reduction</h4>
                  <p className="mt-1 max-w-2xl text-xs leading-5 text-slate-500">
                    Related findings are grouped by service/scenario signature inside a bounded time window. Original findings remain available below; production alerts and incidents are untouched.
                  </p>
                </div>
                <span className="rounded-full bg-cyan-400/[0.08] px-3 py-1.5 text-[10px] text-cyan-200">
                  {snapshotMonitorEpisodeStats?.correlation_window_seconds ?? 300}s correlation window
                </span>
              </div>

              <div className="grid gap-3 border-b border-white/[0.07] p-4 sm:grid-cols-2 xl:grid-cols-4">
                {[
                  { label: 'Open episodes', value: snapshotMonitorEpisodeStats?.open ?? 0, tint: 'text-amber-300', surface: 'bg-amber-300/10', icon: AlertTriangle },
                  { label: 'Grouped findings', value: snapshotMonitorEpisodeStats?.grouped_findings ?? 0, tint: 'text-cyan-300', surface: 'bg-cyan-300/10', icon: Layers },
                  { label: 'Noise suppressed', value: snapshotMonitorEpisodeStats?.suppressed_findings ?? 0, tint: 'text-emerald-300', surface: 'bg-emerald-300/10', icon: Filter },
                  { label: 'Noise reduction', value: `${snapshotMonitorEpisodeStats?.noise_reduction_percent ?? 0}%`, tint: 'text-violet-300', surface: 'bg-violet-300/10', icon: Activity },
                ].map((metric) => {
                  const Icon = metric.icon
                  return (
                    <div key={metric.label} className="rounded-xl border border-white/[0.06] bg-white/[0.015] p-4">
                      <div className="flex items-center justify-between gap-2">
                        <p className="text-xs text-slate-400">{metric.label}</p>
                        <span className={`rounded-lg p-2 ${metric.surface} ${metric.tint}`}><Icon size={14} /></span>
                      </div>
                      <p className="mt-3 text-2xl font-semibold tabular-nums text-slate-100">{metric.value}</p>
                    </div>
                  )
                })}
              </div>

              <div className="overflow-x-auto">
                <table className="w-full min-w-[980px] text-left text-xs">
                  <thead className="bg-white/[0.02] text-[10px] uppercase tracking-wider text-slate-500">
                    <tr>
                      <th className="px-5 py-4 font-medium">Severity</th>
                      <th className="px-5 py-4 font-medium">Correlated episode</th>
                      <th className="px-5 py-4 font-medium">Occurrences</th>
                      <th className="px-5 py-4 font-medium">Snapshots</th>
                      <th className="px-5 py-4 font-medium">Last seen</th>
                      <th className="px-5 py-4 font-medium">State</th>
                      <th className="px-5 py-4 text-right font-medium">Actions</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-white/[0.05]">
                    {snapshotMonitorEpisodes.map((episode) => (
                      <tr key={episode.id} className="transition hover:bg-white/[0.02]">
                        <td className="px-5 py-4"><span className={`rounded-full px-2.5 py-1 text-[10px] font-semibold ${episode.severity === 'critical' ? 'bg-rose-400/10 text-rose-300' : episode.severity === 'warning' ? 'bg-amber-400/10 text-amber-300' : 'bg-sky-400/10 text-sky-300'}`}>{episode.severity}</span></td>
                        <td className="max-w-[360px] px-5 py-4">
                          <p className="font-medium text-slate-200">{episode.title}</p>
                          <p className="mt-1 text-[10px] text-slate-500">{episode.family.replaceAll('_', ' ')} · {episode.scope}</p>
                          <p className="mt-1 max-w-[340px] truncate text-[10px] text-slate-600">{episode.last_message}</p>
                        </td>
                        <td className="px-5 py-4 tabular-nums text-slate-300">
                          <span className="font-semibold">{episode.occurrence_count}</span>
                          <span className="ml-1 text-[10px] text-slate-500">({episode.suppressed_count} grouped)</span>
                        </td>
                        <td className="px-5 py-4 tabular-nums text-slate-400">{episode.distinct_snapshots}</td>
                        <td className="px-5 py-4 whitespace-nowrap text-slate-500">{formatTime(episode.last_seen)}</td>
                        <td className="px-5 py-4"><span className={`rounded-full px-2.5 py-1 text-[10px] ${episode.status === 'open' ? 'bg-amber-400/10 text-amber-300' : episode.status === 'acknowledged' ? 'bg-cyan-400/10 text-cyan-300' : 'bg-emerald-400/10 text-emerald-300'}`}>{episode.status}</span></td>
                        <td className="px-5 py-4"><div className="flex justify-end gap-2">
                          {episode.status === 'open' && <button type="button" onClick={() => void transitionSnapshotMonitorEpisode(episode.id, 'acknowledge')} disabled={snapshotMonitorEpisodeActionId === episode.id} className="rounded-lg border border-cyan-400/20 px-2.5 py-1.5 text-[10px] text-cyan-200 transition hover:bg-cyan-400/[0.06] disabled:opacity-50">Acknowledge</button>}
                          {episode.status !== 'resolved' && <button type="button" onClick={() => void transitionSnapshotMonitorEpisode(episode.id, 'resolve')} disabled={snapshotMonitorEpisodeActionId === episode.id} className="rounded-lg border border-emerald-400/20 px-2.5 py-1.5 text-[10px] text-emerald-200 transition hover:bg-emerald-400/[0.06] disabled:opacity-50">Resolve</button>}
                          {episode.status === 'resolved' && <span className="text-[10px] text-slate-600">Closed</span>}
                        </div></td>
                      </tr>
                    ))}
                    {!snapshotMonitorEpisodes.length && <tr><td colSpan={7} className="px-5 py-10 text-center text-slate-500">{snapshotMonitorLoading ? 'Loading correlated episodes...' : 'No correlated shadow episodes yet. New findings will be grouped automatically.'}</td></tr>}
                  </tbody>
                </table>
              </div>
              <div className="border-t border-white/[0.07] px-5 py-3 text-[10px] text-slate-600">
                {snapshotMonitorEpisodeStats?.total_episodes ?? 0} episodes · {snapshotMonitorEpisodeStats?.resolved ?? 0} resolved · Grouping never deletes or modifies original findings.
              </div>
            </div>

            <div className="overflow-hidden rounded-2xl border border-white/[0.07] bg-[#101917]">
              <div className="flex flex-col justify-between gap-3 border-b border-white/[0.07] p-5 lg:flex-row lg:items-center">
                <div>
                  <div className="mb-2 inline-flex items-center gap-2 rounded-full border border-amber-400/15 bg-amber-400/[0.06] px-3 py-1 text-[10px] font-semibold tracking-wider text-amber-300">
                    <AlertTriangle size={12} /> SHADOW-ONLY FINDINGS
                  </div>
                  <h4 className="font-semibold">Automated anomaly & failure monitoring</h4>
                  <p className="mt-1 max-w-2xl text-xs leading-5 text-slate-500">
                    Reviews new candidate predictions, confidence, missing peers, rejected snapshots and inference failures. Findings never create production incidents or modify production alerts.
                  </p>
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <span className={`rounded-full px-2.5 py-1 text-[9px] font-semibold uppercase tracking-wider ${snapshotMonitorStatus?.enabled ? 'bg-emerald-400/10 text-emerald-300' : 'bg-amber-400/10 text-amber-300'}`}>
                    {snapshotMonitorStatus?.enabled ? snapshotMonitorStatus.mode.replaceAll('_', ' ') : 'Unavailable'}
                  </span>
                  <button
                    type="button"
                    onClick={() => setSnapshotMonitorRefreshToken((value) => value + 1)}
                    disabled={snapshotMonitorLoading}
                    className="inline-flex items-center gap-2 rounded-xl border border-white/10 px-3 py-2 text-xs text-slate-300 transition hover:bg-white/[0.04] disabled:opacity-50"
                  >
                    <RefreshCw size={13} className={snapshotMonitorLoading ? 'animate-spin' : ''} /> Refresh findings
                  </button>
                </div>
              </div>

              <div className="grid gap-3 border-b border-white/[0.07] p-4 sm:grid-cols-2 xl:grid-cols-4">
                {[
                  { label: 'Open findings', value: snapshotMonitorStats?.open ?? 0, tint: 'text-amber-300', surface: 'bg-amber-300/10', icon: AlertTriangle },
                  { label: 'Acknowledged', value: snapshotMonitorStats?.acknowledged ?? 0, tint: 'text-cyan-300', surface: 'bg-cyan-300/10', icon: CheckCheck },
                  { label: 'Resolved', value: snapshotMonitorStats?.resolved ?? 0, tint: 'text-emerald-300', surface: 'bg-emerald-300/10', icon: CheckCircle2 },
                  { label: 'Total findings', value: snapshotMonitorStats?.total_findings ?? 0, tint: 'text-violet-300', surface: 'bg-violet-300/10', icon: Database },
                ].map((metric) => {
                  const Icon = metric.icon
                  return (
                    <div key={metric.label} className="rounded-xl border border-white/[0.06] bg-white/[0.015] p-4">
                      <div className="flex items-center justify-between gap-2">
                        <p className="text-xs text-slate-400">{metric.label}</p>
                        <span className={`rounded-lg p-2 ${metric.surface} ${metric.tint}`}><Icon size={14} /></span>
                      </div>
                      <p className="mt-3 text-2xl font-semibold tabular-nums text-slate-100">{snapshotMonitorLoading && !snapshotMonitorStats ? '...' : metric.value}</p>
                    </div>
                  )
                })}
              </div>

              <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/[0.07] px-5 py-3">
                <div className="flex flex-wrap items-center gap-2 text-[10px]">
                  <span className="text-slate-500">Severity:</span>
                  <span className="rounded-full bg-rose-400/10 px-2 py-1 text-rose-300">Critical {snapshotMonitorStats?.by_severity?.critical ?? 0}</span>
                  <span className="rounded-full bg-amber-400/10 px-2 py-1 text-amber-300">Warning {snapshotMonitorStats?.by_severity?.warning ?? 0}</span>
                  <span className="rounded-full bg-sky-400/10 px-2 py-1 text-sky-300">Info {snapshotMonitorStats?.by_severity?.info ?? 0}</span>
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <select
                    value={snapshotMonitorStatusFilter}
                    onChange={(event) => setSnapshotMonitorStatusFilter(event.target.value as 'all' | 'open' | 'acknowledged' | 'resolved')}
                    className="rounded-lg border border-white/10 bg-[#0b1211] px-3 py-2 text-[10px] text-slate-300 outline-none focus:border-cyan-400/40"
                    aria-label="Filter shadow findings by status"
                  >
                    <option value="all">All statuses</option>
                    <option value="open">Open</option>
                    <option value="acknowledged">Acknowledged</option>
                    <option value="resolved">Resolved</option>
                  </select>
                  <select
                    value={snapshotMonitorSeverityFilter}
                    onChange={(event) => setSnapshotMonitorSeverityFilter(event.target.value as 'all' | 'critical' | 'warning' | 'info')}
                    className="rounded-lg border border-white/10 bg-[#0b1211] px-3 py-2 text-[10px] text-slate-300 outline-none focus:border-cyan-400/40"
                    aria-label="Filter shadow findings by severity"
                  >
                    <option value="all">All severities</option>
                    <option value="critical">Critical</option>
                    <option value="warning">Warning</option>
                    <option value="info">Info</option>
                  </select>
                </div>
              </div>

              {snapshotMonitorError && (
                <div className="m-4 rounded-xl border border-rose-400/20 bg-rose-400/[0.06] p-3 text-xs text-rose-300">
                  <p className="font-semibold">Monitor request failed</p>
                  <p className="mt-1 text-rose-200/70">{snapshotMonitorError}</p>
                </div>
              )}
              {snapshotMonitorNotice && (
                <div className="mx-4 mt-4 rounded-xl border border-emerald-400/20 bg-emerald-400/[0.05] px-3 py-2 text-xs text-emerald-300">{snapshotMonitorNotice}</div>
              )}

              <div className="overflow-x-auto">
                <table className="w-full min-w-[1120px] text-left text-xs">
                  <thead className="bg-white/[0.02] text-[10px] uppercase tracking-wider text-slate-500">
                    <tr>
                      <th className="px-5 py-4 font-medium">Severity</th>
                      <th className="px-5 py-4 font-medium">Finding</th>
                      <th className="px-5 py-4 font-medium">Service / scenario</th>
                      <th className="px-5 py-4 font-medium">Confidence</th>
                      <th className="px-5 py-4 font-medium">Snapshot</th>
                      <th className="px-5 py-4 font-medium">Detected</th>
                      <th className="px-5 py-4 font-medium">State</th>
                      <th className="px-5 py-4 text-right font-medium">Actions</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-white/[0.05]">
                    {snapshotMonitorFindings.map((finding) => (
                      <tr key={finding.id} className="transition hover:bg-white/[0.02]">
                        <td className="px-5 py-4">
                          <span className={`rounded-full px-2.5 py-1 text-[10px] font-semibold ${finding.severity === 'critical' ? 'bg-rose-400/10 text-rose-300' : finding.severity === 'warning' ? 'bg-amber-400/10 text-amber-300' : 'bg-sky-400/10 text-sky-300'}`}>
                            {finding.severity}
                          </span>
                        </td>
                        <td className="max-w-[340px] px-5 py-4">
                          <p className="font-medium text-slate-200">{finding.alert_type.replaceAll('_', ' ')}</p>
                          <p className="mt-1 text-[10px] leading-4 text-slate-500">{finding.message}</p>
                        </td>
                        <td className="px-5 py-4">
                          <p className="text-slate-300">{finding.service_name ?? 'Snapshot-wide'}</p>
                          <p className="mt-1 text-[10px] text-slate-500">{finding.scenario?.replaceAll('_', ' ') ?? '—'}</p>
                        </td>
                        <td className="px-5 py-4 tabular-nums text-slate-400">{typeof finding.confidence === 'number' ? `${(finding.confidence * 100).toFixed(1)}%` : '—'}</td>
                        <td className="px-5 py-4">
                          <p className="max-w-[180px] truncate font-mono text-[10px] text-slate-400" title={finding.snapshot_id}>{finding.snapshot_id}</p>
                          <p className="mt-1 text-[9px] text-slate-600">Result #{finding.snapshot_result_id ?? '—'}</p>
                        </td>
                        <td className="px-5 py-4 whitespace-nowrap text-slate-500">{formatTime(finding.created_at)}</td>
                        <td className="px-5 py-4">
                          <span className={`rounded-full px-2.5 py-1 text-[10px] ${finding.status === 'open' ? 'bg-amber-400/10 text-amber-300' : finding.status === 'acknowledged' ? 'bg-cyan-400/10 text-cyan-300' : 'bg-emerald-400/10 text-emerald-300'}`}>{finding.status}</span>
                        </td>
                        <td className="px-5 py-4">
                          <div className="flex justify-end gap-2">
                            {finding.status === 'open' && (
                              <button
                                type="button"
                                onClick={() => void transitionSnapshotMonitorFinding(finding.id, 'acknowledge')}
                                disabled={snapshotMonitorActionId === finding.id}
                                className="rounded-lg border border-cyan-400/20 px-2.5 py-1.5 text-[10px] text-cyan-200 transition hover:bg-cyan-400/[0.06] disabled:opacity-50"
                              >Acknowledge</button>
                            )}
                            {finding.status !== 'resolved' && (
                              <button
                                type="button"
                                onClick={() => void transitionSnapshotMonitorFinding(finding.id, 'resolve')}
                                disabled={snapshotMonitorActionId === finding.id}
                                className="rounded-lg border border-emerald-400/20 px-2.5 py-1.5 text-[10px] text-emerald-200 transition hover:bg-emerald-400/[0.06] disabled:opacity-50"
                              >Resolve</button>
                            )}
                            {finding.status === 'resolved' && <span className="text-[10px] text-slate-600">Closed</span>}
                          </div>
                        </td>
                      </tr>
                    ))}
                    {!snapshotMonitorFindings.length && (
                      <tr>
                        <td colSpan={8} className="px-5 py-12 text-center">
                          <p className="text-sm text-slate-400">{snapshotMonitorLoading ? 'Loading shadow findings...' : 'No shadow findings match these filters.'}</p>
                          {!snapshotMonitorLoading && snapshotMonitorTotal === 0 && (
                            <p className="mx-auto mt-2 max-w-xl text-[10px] leading-5 text-slate-600">The monitor evaluates snapshots processed after it was enabled. Existing snapshot history is not backfilled. Submit new snapshots to generate operational findings.</p>
                          )}
                        </td>
                      </tr>
                    )}
                  </tbody>
                </table>
              </div>
              <div className="flex flex-col justify-between gap-2 border-t border-white/[0.07] px-5 py-3 sm:flex-row sm:items-center">
                <p className="text-[10px] text-slate-500">{snapshotMonitorTotal.toLocaleString()} findings · Showing up to 100 newest matching records</p>
                <p className="text-[10px] text-slate-600">Thresholds: slow ≥ {snapshotMonitorStatus?.slow_snapshot_threshold_ms ?? '—'} ms · low confidence &lt; {(snapshotMonitorStatus?.low_confidence_threshold ?? 0.6) * 100}% · auto-refresh 10 s</p>
              </div>
            </div>

            <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
              {[
                { label: 'Total snapshots', value: snapshotStats?.total_snapshots, note: 'Persisted snapshot requests', icon: Database, tint: 'text-cyan-300', surface: 'bg-cyan-300/10' },
                { label: 'Successful', value: snapshotStats?.successful, note: `${snapshotDerived.successRate.toFixed(2)}% cumulative success rate`, icon: CheckCircle2, tint: 'text-emerald-300', surface: 'bg-emerald-300/10' },
                { label: 'Rejected / failed', value: snapshotStats ? snapshotStats.rejected + snapshotStats.failed : undefined, note: `${snapshotStats?.rejected ?? 0} rejected · ${snapshotStats?.failed ?? 0} failed`, icon: AlertTriangle, tint: 'text-amber-300', surface: 'bg-amber-300/10' },
                { label: 'Average runtime', value: typeof snapshotStats?.average_duration_ms === 'number' ? `${snapshotStats.average_duration_ms.toFixed(1)} ms` : '—', note: 'Persisted snapshot inference duration', icon: Clock3, tint: 'text-sky-300', surface: 'bg-sky-300/10' },
              ].map((metric) => {
                const Icon = metric.icon
                return (
                  <div key={metric.label} className="rounded-2xl border border-white/[0.07] bg-[#101917] p-4">
                    <div className="flex items-center justify-between gap-3">
                      <p className="text-xs text-slate-400">{metric.label}</p>
                      <div className={`rounded-lg p-2 ${metric.surface} ${metric.tint}`}><Icon size={15} /></div>
                    </div>
                    <p className="mt-3 text-2xl font-semibold tabular-nums text-slate-100">{snapshotLoading && !snapshotStats ? '...' : metric.value ?? '—'}</p>
                    <p className="mt-1 text-[10px] text-slate-600">{metric.note}</p>
                  </div>
                )
              })}
            </div>

            <div className="grid gap-4 xl:grid-cols-3">
              <div className="rounded-2xl border border-white/[0.07] bg-[#101917] p-5 xl:col-span-2">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <h4 className="font-semibold">Scenario predictions</h4>
                    <p className="mt-1 text-xs text-slate-500">Distribution across the latest fetched successful snapshot records.</p>
                  </div>
                  <span className="text-[10px] text-slate-600">{snapshotDerived.predictionCount} service predictions</span>
                </div>
                {snapshotDerived.scenarios.length ? (
                  <div className="mt-5 space-y-4">
                    {snapshotDerived.scenarios.map((item) => {
                      const percentage = snapshotDerived.predictionCount > 0 ? item.count / snapshotDerived.predictionCount * 100 : 0
                      return (
                        <div key={item.scenario}>
                          <div className="mb-2 flex items-center justify-between gap-3 text-xs">
                            <span className="capitalize text-slate-300">{item.scenario.replaceAll('_', ' ')}</span>
                            <span className="tabular-nums text-slate-500">{item.count} · {percentage.toFixed(1)}%</span>
                          </div>
                          <div className="h-2 overflow-hidden rounded-full bg-white/[0.06]"><div className="h-full rounded-full bg-cyan-400" style={{ width: `${percentage}%` }} /></div>
                        </div>
                      )
                    })}
                  </div>
                ) : (
                  <div className="flex min-h-28 items-center justify-center text-center text-xs text-slate-500">No successful snapshot predictions in the current result window.</div>
                )}
              </div>
              <div className="rounded-2xl border border-white/[0.07] bg-[#101917] p-5">
                <h4 className="font-semibold">Service prediction coverage</h4>
                <p className="mt-1 text-xs text-slate-500">Predictions returned by service in the latest result window.</p>
                <div className="mt-5 space-y-3">
                  {['auth-service', 'order-service', 'payment-service', 'database-service'].map((service) => {
                    const count = snapshotDerived.services.find((item) => item.service === service)?.count ?? 0
                    return (
                      <div key={service} className="flex items-center justify-between gap-3 text-xs">
                        <span className="text-slate-400">{service}</span>
                        <span className="font-semibold tabular-nums text-slate-200">{count}</span>
                      </div>
                    )
                  })}
                </div>
                <div className="mt-5 border-t border-white/[0.07] pt-4 text-[10px] text-slate-500">
                  Retention: {formatNumber(snapshotStats?.retention_limit)} records · Last success: {formatTime(snapshotStats?.last_success_at ?? undefined)}
                </div>
              </div>
            </div>

            <div className="overflow-hidden rounded-2xl border border-white/[0.07] bg-[#101917]">
              <div className="flex flex-col justify-between gap-4 border-b border-white/[0.07] p-5 lg:flex-row lg:items-center">
                <div>
                  <h4 className="font-semibold">Correlated snapshot history</h4>
                  <p className="mt-1 text-xs text-slate-500">{snapshotTotal.toLocaleString()} matching records · latest 50 available</p>
                </div>
                <select
                  value={snapshotOutcomeFilter}
                  onChange={(event) => setSnapshotOutcomeFilter(event.target.value as 'all' | 'success' | 'rejected' | 'error')}
                  className="rounded-xl border border-white/10 bg-[#0b1211] px-3 py-2.5 text-xs text-slate-300 outline-none focus:border-cyan-400/40"
                  aria-label="Filter snapshot history by outcome"
                >
                  <option value="all">All outcomes</option>
                  <option value="success">Successful</option>
                  <option value="rejected">Rejected</option>
                  <option value="error">Failed</option>
                </select>
              </div>
              {snapshotLoading && <p className="px-5 py-3 text-xs text-slate-500">Refreshing snapshot history...</p>}
              <div className="overflow-x-auto">
                <table className="w-full min-w-[1050px] text-left text-xs">
                  <thead className="bg-white/[0.02] text-[10px] uppercase tracking-wider text-slate-500">
                    <tr>
                      <th className="px-5 py-4 font-medium">Snapshot</th>
                      <th className="px-5 py-4 font-medium">Outcome</th>
                      <th className="px-5 py-4 font-medium">Services</th>
                      <th className="px-5 py-4 font-medium">Missing peers</th>
                      <th className="px-5 py-4 font-medium">Timestamp span</th>
                      <th className="px-5 py-4 font-medium">Runtime</th>
                      <th className="px-5 py-4 font-medium">Recorded</th>
                      <th className="px-5 py-4 font-medium">Details</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-white/[0.05]">
                    {snapshotResults.map((record) => {
                      const expanded = expandedSnapshotId === record.snapshot_id
                      return (
                        <Fragment key={record.id ?? record.snapshot_id}>
                          <tr className="transition hover:bg-white/[0.02]">
                            <td className="px-5 py-4">
                              <p className="max-w-[220px] truncate font-mono text-slate-200" title={record.snapshot_id}>{record.snapshot_id}</p>
                              <p className="mt-1 text-[10px] text-slate-600">#{record.id ?? '—'}</p>
                            </td>
                            <td className="px-5 py-4">
                              <span className={`rounded-full px-2.5 py-1 text-[10px] ${record.status === 'success' ? 'bg-emerald-400/10 text-emerald-300' : record.status === 'rejected' ? 'bg-amber-400/10 text-amber-300' : 'bg-rose-400/10 text-rose-300'}`}>{record.status}</span>
                              {record.idempotent_replay && <p className="mt-1 text-[9px] text-cyan-300">Idempotent replay</p>}
                            </td>
                            <td className="px-5 py-4 tabular-nums text-slate-300">{record.service_count} / 4</td>
                            <td className="px-5 py-4 text-slate-400">{record.missing_services?.length ? record.missing_services.join(', ') : 'None'}</td>
                            <td className="px-5 py-4 tabular-nums text-slate-400">{typeof record.timestamp_span_seconds === 'number' ? `${record.timestamp_span_seconds.toFixed(3)} s` : '—'}</td>
                            <td className="px-5 py-4 tabular-nums text-slate-400">{typeof record.duration_ms === 'number' ? `${record.duration_ms.toFixed(1)} ms` : '—'}</td>
                            <td className="px-5 py-4 text-slate-500">{formatTime(record.created_at)}</td>
                            <td className="px-5 py-4">
                              <button type="button" onClick={() => setExpandedSnapshotId(expanded ? null : record.snapshot_id)} className="inline-flex items-center gap-1 rounded-lg border border-white/10 px-2.5 py-1.5 text-[10px] text-slate-300 hover:bg-white/[0.04]">
                                {expanded ? 'Hide' : 'View'} <ChevronDown size={12} className={expanded ? 'rotate-180 transition' : 'transition'} />
                              </button>
                            </td>
                          </tr>
                          {expanded && (
                            <tr className="bg-[#0b1211]">
                              <td colSpan={8} className="px-5 py-4">
                                {record.reason && <p className="mb-3 text-xs text-amber-300">Rejection reason: {record.reason}</p>}
                                {record.error && <p className="mb-3 text-xs text-rose-300">Error: {record.error}</p>}
                                {record.inference?.predictions?.length ? (
                                  <div className="grid gap-2 md:grid-cols-2 xl:grid-cols-4">
                                    {record.inference.predictions.map((prediction) => (
                                      <div key={`${record.snapshot_id}-${prediction.service_name}`} className="rounded-xl border border-white/[0.07] bg-white/[0.02] p-3">
                                        <p className="text-[10px] text-slate-500">{prediction.service_name}</p>
                                        <p className="mt-1 text-sm font-semibold capitalize text-cyan-200">{prediction.predicted_scenario.replaceAll('_', ' ')}</p>
                                        <p className="mt-1 text-[10px] tabular-nums text-slate-500">Model score: {(prediction.confidence * 100).toFixed(1)}%</p>
                                      </div>
                                    ))}
                                  </div>
                                ) : (
                                  <p className="text-xs text-slate-500">No per-service predictions were recorded for this snapshot.</p>
                                )}
                              </td>
                            </tr>
                          )}
                        </Fragment>
                      )
                    })}
                    {!snapshotResults.length && (
                      <tr><td colSpan={8} className="px-5 py-12 text-center text-slate-500">{snapshotLoading ? 'Loading snapshot history...' : 'No snapshot records match this filter.'}</td></tr>
                    )}
                  </tbody>
                </table>
              </div>
              <div className="flex flex-col justify-between gap-2 border-t border-white/[0.07] px-5 py-4 sm:flex-row sm:items-center">
                <p className="text-[10px] text-slate-500">Last successful snapshot: {formatTime(snapshotStats?.last_success_at ?? undefined)}</p>
                <p className="text-[10px] text-slate-600">Refreshes automatically every 10 seconds. Latest 50 results are shown.</p>
              </div>
            </div>

            <p className="text-[10px] leading-5 text-slate-600">
              Interpretation: these are candidate-model outputs, not production decisions. Confidence is the model's raw score and is not asserted to be calibrated. Simulator and synthetic replay results are not production accuracy claims.
            </p>
          </section>

          <section id="alert-rules" className="scroll-mt-24 space-y-5">
            <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
              <div>
                <div className="mb-2 inline-flex items-center gap-2 rounded-full border border-emerald-400/15 bg-emerald-400/[0.06] px-3 py-1 text-[10px] font-semibold tracking-wider text-emerald-300">
                  <Settings2 size={12} /> RULE MANAGEMENT
                </div>
                <h3 className="text-xl font-semibold">Alert Rules</h3>
                <p className="mt-1 text-xs text-slate-500">
                  Configure threshold-based alerts across telemetry and ML assessments.
                </p>
              </div>
              <button
                type="button"
                onClick={() => {
                  if (alertFormOpen && editingAlertRuleId === null) {
                    resetAlertRuleForm()
                  } else {
                    setEditingAlertRuleId(null)
                    setAlertRuleForm({
                      name: '', metric: 'cpu_percent', operator: '>', threshold: '80',
                      service_name: 'all', predicted_scenario: 'all', cooldown_seconds: '300',
                    })
                    setAlertFormOpen(true)
                    setAlertRuleNotice('')
                  }
                }}
                className="inline-flex items-center justify-center gap-2 rounded-xl border border-emerald-400/20 bg-emerald-400/10 px-4 py-3 text-xs font-semibold text-emerald-300 transition hover:bg-emerald-400/15"
              >
                <Plus size={15} /> {alertFormOpen && editingAlertRuleId === null ? 'Close form' : 'Create alert rule'}
              </button>
            </div>

            {alertRulesError && (
              <div className="rounded-xl border border-amber-400/20 bg-amber-400/[0.06] p-4 text-xs text-amber-300">
                {alertRulesError}
              </div>
            )}
            {alertRuleNotice && (
              <div className="rounded-xl border border-emerald-400/15 bg-emerald-400/[0.05] p-4 text-xs text-emerald-300">
                {alertRuleNotice}
              </div>
            )}

            {alertFormOpen && (
              <form id="alert-rule-form" onSubmit={submitAlertRule} className="rounded-2xl border border-emerald-400/15 bg-[#101917] p-5 md:p-6">
                <div className="mb-5 flex items-center justify-between gap-3">
                  <div>
                    <h4 className="font-semibold">{editingAlertRuleId !== null ? 'Edit alert rule' : 'New alert rule'}</h4>
                    <p className="mt-1 text-xs text-slate-500">Set a metric condition and the scope where it should apply.</p>
                  </div>
                  <button type="button" onClick={resetAlertRuleForm} className="rounded-lg border border-white/10 p-2 text-slate-400 hover:text-white" aria-label="Close rule form">
                    <X size={15} />
                  </button>
                </div>

                <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
                  <label className="space-y-2 text-xs text-slate-400 sm:col-span-2 xl:col-span-1">
                    Rule name
                    <input required minLength={3} maxLength={80} value={alertRuleForm.name} onChange={(event) => setAlertRuleForm((form) => ({ ...form, name: event.target.value }))} placeholder="e.g. High payment latency" className="w-full rounded-xl border border-white/10 bg-[#0b1211] px-3 py-3 text-sm text-slate-200 outline-none focus:border-emerald-400/40" />
                  </label>

                  <label className="space-y-2 text-xs text-slate-400">
                    Metric
                    <select value={alertRuleForm.metric} onChange={(event) => setAlertRuleForm((form) => ({ ...form, metric: event.target.value }))} className="w-full rounded-xl border border-white/10 bg-[#0b1211] px-3 py-3 text-sm text-slate-200 outline-none focus:border-emerald-400/40">
                      {ALERT_METRICS.map((metric) => <option key={metric.value} value={metric.value}>{metric.label}</option>)}
                    </select>
                  </label>

                  <div className="grid grid-cols-[0.8fr_1.2fr] gap-2">
                    <label className="space-y-2 text-xs text-slate-400">
                      Operator
                      <select value={alertRuleForm.operator} onChange={(event) => setAlertRuleForm((form) => ({ ...form, operator: event.target.value }))} className="w-full rounded-xl border border-white/10 bg-[#0b1211] px-3 py-3 text-sm text-slate-200 outline-none focus:border-emerald-400/40">
                        {['>', '>=', '<', '<='].map((operator) => <option key={operator} value={operator}>{operator}</option>)}
                      </select>
                    </label>
                    <label className="space-y-2 text-xs text-slate-400">
                      Threshold
                      <input required type="number" step="any" value={alertRuleForm.threshold} onChange={(event) => setAlertRuleForm((form) => ({ ...form, threshold: event.target.value }))} className="w-full rounded-xl border border-white/10 bg-[#0b1211] px-3 py-3 text-sm text-slate-200 outline-none focus:border-emerald-400/40" />
                    </label>
                  </div>

                  <label className="space-y-2 text-xs text-slate-400">
                    Service scope
                    <select value={alertRuleForm.service_name} onChange={(event) => setAlertRuleForm((form) => ({ ...form, service_name: event.target.value }))} className="w-full rounded-xl border border-white/10 bg-[#0b1211] px-3 py-3 text-sm text-slate-200 outline-none focus:border-emerald-400/40">
                      <option value="all">All services</option>
                      <option value="auth-service">Auth Service</option>
                      <option value="payment-service">Payment Service</option>
                      <option value="database-service">Database Service</option>
                      <option value="order-service">Order Service</option>
                    </select>
                  </label>

                  <label className="space-y-2 text-xs text-slate-400">
                    Predicted scenario
                    <select value={alertRuleForm.predicted_scenario} onChange={(event) => setAlertRuleForm((form) => ({ ...form, predicted_scenario: event.target.value }))} className="w-full rounded-xl border border-white/10 bg-[#0b1211] px-3 py-3 text-sm text-slate-200 outline-none focus:border-emerald-400/40">
                      <option value="all">Any scenario</option>
                      {ALERT_SCENARIOS.map((scenario) => <option key={scenario.value} value={scenario.value}>{scenario.label}</option>)}
                    </select>
                  </label>

                  <label className="space-y-2 text-xs text-slate-400">
                    Cooldown (seconds)
                    <input required type="number" min="0" max="86400" step="1" value={alertRuleForm.cooldown_seconds} onChange={(event) => setAlertRuleForm((form) => ({ ...form, cooldown_seconds: event.target.value }))} className="w-full rounded-xl border border-white/10 bg-[#0b1211] px-3 py-3 text-sm text-slate-200 outline-none focus:border-emerald-400/40" />
                    <span className="block text-[10px] text-slate-600">0 disables cooldown; maximum 24 hours.</span>
                  </label>
                </div>

                <div className="mt-5 flex flex-wrap justify-end gap-2">
                  <button type="button" onClick={resetAlertRuleForm} className="rounded-xl border border-white/10 px-4 py-3 text-xs text-slate-400 hover:text-white">Cancel</button>
                  <button type="submit" disabled={alertRuleSaving} className="rounded-xl bg-emerald-400 px-5 py-3 text-xs font-semibold text-[#07110e] transition hover:bg-emerald-300 disabled:opacity-50">
                    {alertRuleSaving ? 'Saving...' : editingAlertRuleId !== null ? 'Save changes' : 'Create rule'}
                  </button>
                </div>
              </form>
            )}

            <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
              <div className="rounded-2xl border border-white/[0.07] bg-[#101917] p-5">
                <p className="text-xs text-slate-500">Total rules</p>
                <p className="mt-3 text-3xl font-semibold text-slate-100">{alertRules.length}</p>
              </div>
              <div className="rounded-2xl border border-white/[0.07] bg-[#101917] p-5">
                <p className="text-xs text-slate-500">Enabled rules</p>
                <p className="mt-3 text-3xl font-semibold text-emerald-300">{alertRules.filter((rule) => rule.enabled).length}</p>
              </div>
              <div className="rounded-2xl border border-white/[0.07] bg-[#101917] p-5">
                <p className="text-xs text-slate-500">Triggered events retained</p>
                <p className="mt-3 text-3xl font-semibold text-amber-300">{alertEventsTotal.toLocaleString()}</p>
              </div>
              <div className="rounded-2xl border border-white/[0.07] bg-[#101917] p-5">
                <p className="text-xs text-slate-500">Correlated incidents</p>
                <p className="mt-3 text-3xl font-semibold text-sky-300">{alertIncidentsTotal.toLocaleString()}</p>
              </div>
            </div>

            <div className="overflow-hidden rounded-2xl border border-white/[0.07] bg-[#101917]">
              <div className="flex items-center justify-between border-b border-white/[0.07] p-5">
                <div>
                  <h4 className="font-semibold">Configured rules</h4>
                  <p className="mt-1 text-xs text-slate-500">Rules are evaluated on each telemetry ingestion.</p>
                </div>
                <span className="text-[10px] text-slate-500">AUTO-REFRESH · 15 SEC</span>
              </div>

              {alertRulesLoading && alertRules.length === 0 ? (
                <p className="px-5 py-10 text-center text-sm text-slate-500">Loading alert rules...</p>
              ) : alertRules.length === 0 ? (
                <div className="px-5 py-12 text-center">
                  <Settings2 size={28} className="mx-auto text-slate-600" />
                  <p className="mt-3 text-sm text-slate-300">No alert rules configured</p>
                  <p className="mt-1 text-xs text-slate-500">Create a rule to start evaluating incoming telemetry.</p>
                </div>
              ) : (
                <div className="divide-y divide-white/[0.05]">
                  {alertRules.map((rule) => {
                    const metricLabel = ALERT_METRICS.find((metric) => metric.value === rule.metric)?.label ?? rule.metric
                    const scenarioLabel = ALERT_SCENARIOS.find((scenario) => scenario.value === rule.predicted_scenario)?.label ?? rule.predicted_scenario ?? 'Any scenario'
                    return (
                      <div key={rule.id} className="flex flex-col justify-between gap-4 p-5 xl:flex-row xl:items-center">
                        <div className="min-w-0 flex-1">
                          <div className="flex flex-wrap items-center gap-2">
                            <h5 className="text-sm font-semibold text-slate-200">{rule.name}</h5>
                            <span className={`rounded-full px-2.5 py-1 text-[9px] font-semibold ${rule.enabled ? 'bg-emerald-400/10 text-emerald-300' : 'bg-slate-400/10 text-slate-400'}`}>{rule.enabled ? 'ENABLED' : 'PAUSED'}</span>
                            <span className="text-[10px] text-slate-600">RULE #{rule.id}</span>
                          </div>
                          <p className="mt-2 text-xs text-slate-400">{metricLabel} <span className="font-semibold text-emerald-300">{rule.operator} {rule.threshold}</span></p>
                          <p className="mt-1 text-[11px] text-slate-500">{rule.service_name ?? 'All services'} · {scenarioLabel} · {rule.cooldown_seconds}s cooldown</p>
                          <p className="mt-1 text-[10px] text-slate-600">Last triggered: {rule.last_triggered_at ? formatTime(rule.last_triggered_at) : 'Never'}</p>
                        </div>
                        <div className="flex flex-wrap gap-2">
                          <button type="button" onClick={() => beginEditAlertRule(rule)} className="inline-flex items-center gap-1.5 rounded-lg border border-white/10 px-3 py-2 text-xs text-slate-300 hover:border-emerald-400/30 hover:text-emerald-300"><Pencil size={13} /> Edit</button>
                          <button type="button" onClick={() => toggleAlertRule(rule)} className={`rounded-lg border px-3 py-2 text-xs ${rule.enabled ? 'border-amber-400/15 text-amber-300 hover:bg-amber-400/[0.05]' : 'border-emerald-400/15 text-emerald-300 hover:bg-emerald-400/[0.05]'}`}>{rule.enabled ? 'Pause' : 'Enable'}</button>
                          <button type="button" onClick={() => deleteAlertRule(rule)} className="inline-flex items-center gap-1.5 rounded-lg border border-red-400/15 px-3 py-2 text-xs text-red-300 hover:bg-red-400/[0.05]"><Trash2 size={13} /> Delete</button>
                        </div>
                      </div>
                    )
                  })}
                </div>
              )}
            </div>

            <div className="overflow-hidden rounded-2xl border border-white/[0.07] bg-[#101917]">
              <div className="flex flex-col justify-between gap-2 border-b border-white/[0.07] p-5 sm:flex-row sm:items-center">
                <div>
                  <h4 className="font-semibold">Incident queue</h4>
                  <p className="mt-1 text-xs text-slate-500">Repeated alerts from the same rule, service and metric are grouped for 15 minutes.</p>
                </div>
                <span className="text-[10px] text-slate-500">WARNING → HIGH AT 3 EVENTS · CRITICAL AT 10</span>
              </div>
              {alertIncidents.length === 0 ? (
                <div className="px-5 py-10 text-center">
                  <CheckCircle2 size={25} className="mx-auto text-emerald-300" />
                  <p className="mt-3 text-sm text-slate-300">No correlated incidents yet</p>
                  <p className="mt-1 text-xs text-slate-500">When alert rules trigger, incident groups will appear here.</p>
                </div>
              ) : (
                <div className="divide-y divide-white/[0.05]">
                  {alertIncidents.map((incident) => {
                    const severityClass = incident.severity === 'critical'
                      ? 'bg-red-400/10 text-red-300'
                      : incident.severity === 'high'
                        ? 'bg-amber-400/10 text-amber-300'
                        : 'bg-sky-400/10 text-sky-300'
                    const statusClass = incident.status === 'resolved'
                      ? 'bg-emerald-400/10 text-emerald-300'
                      : incident.status === 'acknowledged'
                        ? 'bg-violet-400/10 text-violet-300'
                        : 'bg-amber-400/10 text-amber-300'
                    return (
                      <div key={incident.id} className="flex flex-col justify-between gap-4 p-5 xl:flex-row xl:items-center">
                        <div className="min-w-0 flex-1">
                          <div className="flex flex-wrap items-center gap-2">
                            <span className="text-xs font-semibold text-slate-200">INCIDENT #{incident.id}</span>
                            <span className={`rounded-full px-2.5 py-1 text-[9px] font-semibold uppercase ${severityClass}`}>{incident.severity}</span>
                            <span className={`rounded-full px-2.5 py-1 text-[9px] font-semibold uppercase ${statusClass}`}>{incident.status}</span>
                            <span className="text-[10px] text-slate-600">{incident.event_count} event{incident.event_count === 1 ? '' : 's'}</span>
                          </div>
                          <p className="mt-2 text-sm font-medium text-slate-200">{incident.rule_name} <span className="font-normal text-slate-500">· {incident.service_name}</span></p>
                          <p className="mt-1 text-xs text-slate-400">{incident.summary}</p>
                          <p className="mt-2 text-[10px] text-slate-600">First seen {formatTime(incident.first_seen)} · Last seen {formatTime(incident.last_seen)} · {(incident.predicted_scenario ?? 'scenario unavailable').replaceAll('_', ' ')}</p>
                        </div>
                        <div className="flex flex-wrap gap-2">
                          <button type="button" onClick={() => loadIncidentDetail(incident)} disabled={incidentDetailLoading} className="rounded-lg border border-sky-400/20 px-3 py-2 text-xs text-sky-300 hover:bg-sky-400/[0.06] disabled:opacity-40">Investigate</button>
                          {incident.status === 'open' && (
                            <button type="button" onClick={() => updateIncidentStatus(incident, 'acknowledged')} className="rounded-lg border border-violet-400/20 px-3 py-2 text-xs text-violet-300 hover:bg-violet-400/[0.06]">Acknowledge</button>
                          )}
                          {incident.status !== 'resolved' && (
                            <button type="button" onClick={() => updateIncidentStatus(incident, 'resolved')} className="rounded-lg border border-emerald-400/20 px-3 py-2 text-xs text-emerald-300 hover:bg-emerald-400/[0.06]">Resolve</button>
                          )}
                          {incident.status !== 'open' && (
                            <button type="button" onClick={() => updateIncidentStatus(incident, 'open')} className="rounded-lg border border-white/10 px-3 py-2 text-xs text-slate-300 hover:border-emerald-400/30">Reopen</button>
                          )}
                        </div>
                      </div>
                    )
                  })}
                </div>
              )}
              {incidentDetailError && (
                <div className="border-t border-red-400/10 bg-red-400/[0.04] px-5 py-3 text-xs text-red-300">{incidentDetailError}</div>
              )}
              {incidentDetailLoading && (
                <div className="border-t border-white/[0.07] px-5 py-3 text-xs text-slate-400">Loading incident evidence…</div>
              )}
              {selectedIncidentDetail && (
                <div className="border-t border-sky-400/15 bg-[#0b1513] p-5">
                  <div className="flex flex-wrap items-start justify-between gap-3">
                    <div>
                      <p className="text-[10px] font-semibold uppercase tracking-[0.18em] text-sky-300">Incident investigation · #{selectedIncidentDetail.incident.id}</p>
                      <h5 className="mt-1 text-sm font-semibold text-slate-100">Telemetry and ML evidence</h5>
                      <p className="mt-1 text-xs text-slate-500">Evidence is captured when a new alert fires. Older alert records may not contain snapshots.</p>
                    </div>
                    <button type="button" onClick={() => setSelectedIncidentDetail(null)} className="rounded-lg border border-white/10 px-3 py-2 text-xs text-slate-300 hover:border-white/20">Close</button>
                  </div>
                  {(() => {
                    const latest = selectedIncidentDetail.events.find((event) => event.evidence?.telemetry || event.evidence?.intelligence)?.evidence
                    const telemetry = latest?.telemetry
                    const intelligence = latest?.intelligence
                    const metricCard = (label: string, value: string) => (
                      <div className="rounded-xl border border-white/[0.07] bg-white/[0.02] p-3">
                        <p className="text-[10px] text-slate-500">{label}</p>
                        <p className="mt-2 text-lg font-semibold text-slate-100">{value}</p>
                      </div>
                    )
                    return (
                      <>
                        <div className="mt-4 grid grid-cols-2 gap-2 lg:grid-cols-4">
                          {metricCard('CPU utilization', typeof telemetry?.cpu_percent === 'number' ? `${telemetry.cpu_percent.toFixed(1)}%` : '—')}
                          {metricCard('Memory utilization', typeof telemetry?.memory_percent === 'number' ? `${telemetry.memory_percent.toFixed(1)}%` : '—')}
                          {metricCard('Latency', typeof telemetry?.latency_ms === 'number' ? `${telemetry.latency_ms.toFixed(1)} ms` : '—')}
                          {metricCard('Request rate', typeof telemetry?.request_rate === 'number' ? `${telemetry.request_rate.toFixed(1)} req/s` : '—')}
                        </div>
                        <div className="mt-3 grid gap-3 lg:grid-cols-2">
                          <div className="rounded-xl border border-white/[0.07] bg-white/[0.02] p-4">
                            <p className="text-xs font-semibold text-slate-200">Latest telemetry snapshot</p>
                            <div className="mt-3 grid grid-cols-2 gap-3 text-xs">
                              <div><p className="text-slate-500">Service status</p><p className="mt-1 text-slate-200">{telemetry?.status ?? 'Unavailable'}</p></div>
                              <div><p className="text-slate-500">Error rate</p><p className="mt-1 text-slate-200">{typeof telemetry?.error_rate === 'number' ? `${(telemetry.error_rate * 100).toFixed(2)}%` : '—'}</p></div>
                              <div><p className="text-slate-500">Host</p><p className="mt-1 break-all text-slate-200">{telemetry?.host ?? 'Unavailable'}</p></div>
                              <div><p className="text-slate-500">Sample time</p><p className="mt-1 text-slate-200">{telemetry?.timestamp ? formatTime(telemetry.timestamp) : 'Unavailable'}</p></div>
                            </div>
                          </div>
                          <div className="rounded-xl border border-white/[0.07] bg-white/[0.02] p-4">
                            <p className="text-xs font-semibold text-slate-200">ML assessment</p>
                            <div className="mt-3 grid grid-cols-2 gap-3 text-xs">
                              <div><p className="text-slate-500">Assessment</p><p className="mt-1 text-slate-200">{intelligence?.assessment ?? intelligence?.anomaly_status ?? 'Unavailable'}</p></div>
                              <div><p className="text-slate-500">Predicted scenario</p><p className="mt-1 text-slate-200">{(intelligence?.predicted_scenario ?? 'Unavailable').replaceAll('_', ' ')}</p></div>
                              <div><p className="text-slate-500">Anomaly score</p><p className="mt-1 text-slate-200">{typeof intelligence?.anomaly_score === 'number' ? intelligence.anomaly_score.toFixed(4) : '—'}</p></div>
                              <div><p className="text-slate-500">Classification confidence</p><p className="mt-1 text-slate-200">{typeof intelligence?.classification_confidence === 'number' ? `${(intelligence.classification_confidence * 100).toFixed(1)}%` : '—'}</p></div>
                            </div>
                            {intelligence?.interpretation && <p className="mt-3 border-t border-white/[0.06] pt-3 text-[11px] leading-5 text-slate-400">{intelligence.interpretation}</p>}
                          </div>
                        </div>
                        <div className="mt-4 overflow-hidden rounded-xl border border-white/[0.07]">
                          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.07] px-4 py-3">
                            <p className="text-xs font-semibold text-slate-200">Incident event timeline</p>
                            <p className="text-[10px] text-slate-500">{selectedIncidentDetail.evidence_available_count} of {selectedIncidentDetail.total_events} events with evidence</p>
                          </div>
                          <div className="divide-y divide-white/[0.05]">
                            {selectedIncidentDetail.events.map((event) => (
                              <div key={event.id} className="flex flex-col gap-2 px-4 py-3 sm:flex-row sm:items-center sm:justify-between">
                                <div>
                                  <p className="text-xs font-medium text-slate-200">{event.message}</p>
                                  <p className="mt-1 text-[10px] text-slate-500">{formatTime(event.created_at)} · {event.evidence ? 'Telemetry + ML snapshot captured' : 'No evidence snapshot (historical event)'}</p>
                                </div>
                                <span className="text-[10px] text-slate-500">{(event.predicted_scenario ?? 'scenario unavailable').replaceAll('_', ' ')}</span>
                              </div>
                            ))}
                            {selectedIncidentDetail.events.length === 0 && <p className="px-4 py-5 text-center text-xs text-slate-500">No alert events are currently linked to this incident.</p>}
                          </div>
                        </div>
                        {selectedIncidentDetail.evidence_available_count === 0 && (
                          <p className="mt-3 rounded-lg border border-amber-400/15 bg-amber-400/[0.04] p-3 text-[11px] leading-5 text-amber-200">No snapshots are available for this incident. Evidence capture applies to alert events created after Task 53 is installed.</p>
                        )}
                      </>
                    )
                  })()}
                </div>
              )}
            </div>

            <div className="overflow-hidden rounded-2xl border border-white/[0.07] bg-[#101917]">
              <div className="border-b border-white/[0.07] p-5">
                <h4 className="font-semibold">Triggered alert history</h4>
                <p className="mt-1 text-xs text-slate-500">Persistent events generated when a rule condition is met.</p>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full min-w-[900px] text-left text-xs">
                  <thead className="bg-white/[0.02] text-[10px] uppercase tracking-wider text-slate-500">
                    <tr>
                      <th className="px-5 py-4 font-medium">Time</th>
                      <th className="px-5 py-4 font-medium">Incident</th>
                      <th className="px-5 py-4 font-medium">Rule</th>
                      <th className="px-5 py-4 font-medium">Service</th>
                      <th className="px-5 py-4 font-medium">Observed condition</th>
                      <th className="px-5 py-4 font-medium">Predicted scenario</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-white/[0.05]">
                    {alertEvents.map((item) => (
                      <tr key={item.id} className="hover:bg-white/[0.02]">
                        <td className="whitespace-nowrap px-5 py-4 text-slate-500">{formatTime(item.created_at)}</td>
                        <td className="px-5 py-4 text-sky-300">{item.incident_id ? `#${item.incident_id}` : '—'}</td>
                        <td className="px-5 py-4 font-medium text-slate-300">{item.rule_name}<span className="mt-1 block text-[10px] text-slate-600">Rule #{item.rule_id}</span></td>
                        <td className="px-5 py-4 text-slate-400">{item.service_name}</td>
                        <td className="px-5 py-4 text-slate-300">{item.message}</td>
                        <td className="px-5 py-4 text-slate-400">{(item.predicted_scenario ?? '—').replaceAll('_', ' ')}</td>
                      </tr>
                    ))}
                    {!alertRulesLoading && alertEvents.length === 0 && (
                      <tr><td colSpan={6} className="px-5 py-10 text-center text-slate-500">No triggered alert events yet.</td></tr>
                    )}
                  </tbody>
                </table>
              </div>
              <div className="flex flex-col justify-between gap-3 border-t border-white/[0.07] px-5 py-4 sm:flex-row sm:items-center">
                <p className="text-[11px] text-slate-500">Showing {alertEventsTotal === 0 ? 0 : alertEventsPage * 10 + 1} – {Math.min((alertEventsPage + 1) * 10, alertEventsTotal)} of {alertEventsTotal.toLocaleString()} events</p>
                <div className="flex items-center gap-2">
                  <button type="button" disabled={alertEventsPage === 0 || alertRulesLoading} onClick={() => setAlertEventsPage((page) => Math.max(0, page - 1))} className="rounded-lg border border-white/10 px-3 py-2 text-xs text-slate-300 disabled:opacity-30">Previous</button>
                  <span className="px-2 text-xs text-slate-500">Page {alertEventsPage + 1} of {Math.max(1, Math.ceil(alertEventsTotal / 10))}</span>
                  <button type="button" disabled={(alertEventsPage + 1) * 10 >= alertEventsTotal || alertRulesLoading} onClick={() => setAlertEventsPage((page) => page + 1)} className="rounded-lg border border-white/10 px-3 py-2 text-xs text-slate-300 disabled:opacity-30">Next</button>
                </div>
              </div>
            </div>

            <p className="text-[10px] leading-5 text-slate-600">
              Rules are evaluated when telemetry is ingested. Matching rule/service/metric alerts are grouped for 15 minutes; resolving an incident closes that group. Severity is a recurrence heuristic (high at 3 events, critical at 10), not an ML probability. Changing a rule resets its cooldown timestamp. Deleting a rule does not delete its existing alert history.
              ML confidence and anomaly scores remain model outputs, not calibrated probabilities.
            </p>
          </section>

          <footer className="flex flex-col justify-between gap-2 pb-3 text-[10px] text-slate-600 sm:flex-row">
            <span>TRACEGUARD · AI-POWERED OBSERVABILITY PLATFORM</span>
            <span>Backend: FastAPI · Intelligence: ML Engine · Storage: SQLite</span>
          </footer>
        </div>
      </main>
    </div>
  )
}

export default App
