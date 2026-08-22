<template>
  <main class="app-shell">
    <aside class="sidebar">
      <section class="brand">
        <div class="brand-mark">UP</div>
        <div>
          <h1>UniPath</h1>
          <p>多 Agent 留学申请助手</p>
        </div>
      </section>

      <section class="panel">
        <div class="panel-heading">
          <h2>后端</h2>
          <span class="pill">{{ currentBackend.label }}</span>
        </div>
        <label>
          <span>Python API</span>
          <input v-model="settings.endpoints.python" @change="persist" placeholder="/api/python" />
        </label>
        <label>
          <span>用户 ID</span>
          <input v-model="settings.userId" @change="persist" placeholder="u1001" />
        </label>
        <label>
          <span>会话 ID</span>
          <input v-model="settings.conversationId" @change="persist" placeholder="自动生成" />
        </label>

        <div class="actions">
          <button @click="checkHealth">健康检查</button>
          <button @click="loadStats">刷新状态</button>
        </div>
      </section>

      <section class="panel status-panel">
        <div class="panel-heading">
          <h2>状态</h2>
          <span :class="['status-dot', healthOk ? 'online' : 'offline']"></span>
        </div>
        <dl>
          <div>
            <dt>当前后端</dt>
            <dd>{{ currentBackend.label }}</dd>
          </div>
          <div>
            <dt>健康状态</dt>
            <dd :class="healthOk ? 'ok' : 'muted'">{{ healthLabel }}</dd>
          </div>
          <div>
            <dt>知识片段</dt>
            <dd>{{ knowledgeCount }}</dd>
          </div>
        </dl>
        <pre v-if="statusText">{{ statusText }}</pre>
      </section>
    </aside>

    <section class="workspace">
      <header class="workspace-header">
        <div>
          <span class="eyebrow">UniPath 留学申请规划系统</span>
          <h2>申请咨询工作台</h2>
          <p>{{ currentBackend.baseUrl }}</p>
        </div>
        <div class="header-actions">
          <a :href="docsUrl" target="_blank" rel="noreferrer">API 文档</a>
        </div>
      </header>

      <section class="chat-panel">
        <div class="messages" ref="messageList">
          <article v-for="item in messages" :key="item.id" :class="['message', item.role]">
            <div class="message-meta">
              <span>{{ item.role === 'user' ? '你' : 'UniPath' }}</span>
              <small v-if="item.meta">{{ item.meta }}</small>
            </div>
            <p>{{ item.content }}</p>
            <section v-if="item.route" class="route-card">
              <div class="agent-row">
                <span :class="['agent-badge', `agent-${item.route.primaryAgent}`]">主处理：{{ agentLabel(item.route.primaryAgent) }}</span>
                <span v-for="agent in item.route.supportingAgents" :key="agent" :class="['agent-badge', `agent-${agent}`]">辅助：{{ agentLabel(agent) }}</span>
              </div>
              <dl class="route-details">
                <div><dt>识别到的需求</dt><dd>{{ intentLabel(item.route.intent) }}</dd></div>
                <div><dt>路由把握度</dt><dd>{{ confidenceLabel(item.route.routingConfidence) }}</dd></div>
                <div><dt>处理耗时</dt><dd>{{ latencyLabel(item.route.latencyMs) }}</dd></div>
                <div><dt>院校知识库</dt><dd>{{ item.route.knowledgeUsed ? '已引用审核资料' : '本次未使用' }}</dd></div>
                <div><dt>知识状态</dt><dd>{{ ragStatusLabel(item.route.ragStatus) }}</dd></div>
              </dl>
              <details v-if="item.route.routingReason">
                <summary>为什么这样分配 Agent</summary>
                <p>{{ item.route.routingReason }}</p>
              </details>
              <p v-if="item.route.knowledgeWarning" class="knowledge-note">{{ item.route.knowledgeWarning }}</p>
            </section>
            <section v-if="item.route?.knowledgeUsed && item.route.knowledgeSources?.length" class="sources-panel">
              <h4>本次引用的官方资料</h4>
              <article v-for="source in item.route.knowledgeSources" :key="source.document_id" class="source-card">
                <strong>{{ source.title }}</strong>
                <dl>
                  <div><dt>学校</dt><dd>{{ source.university }}</dd></div>
                  <div><dt>项目</dt><dd>{{ source.programme }}</dd></div>
                  <div><dt>适用入学年</dt><dd>{{ source.intake }}</dd></div>
                  <div><dt>资料类型</dt><dd>{{ documentTypeLabel(source.document_type) }}</dd></div>
                  <div><dt>核验日期</dt><dd>{{ source.retrieved_at }}</dd></div>
                </dl>
                <a :href="source.source_url" target="_blank" rel="noopener noreferrer">打开学校官方页面 ↗</a>
              </article>
            </section>
          </article>
          <div v-if="messages.length === 0" class="empty-state">
            <h3>开始规划你的留学申请</h3>
            <p>告诉我你的教育背景、目标方向或想了解的项目，也可以直接开始申请规划与文书审阅。</p>
            <div class="quick-prompts">
              <button v-for="prompt in quickPrompts" :key="prompt" type="button" @click="draft = prompt">{{ prompt }}</button>
            </div>
          </div>
        </div>

        <form class="composer" @submit.prevent="sendMessage">
          <textarea v-model="draft" rows="3" placeholder="例如：我是经济学本科，均分75，想申请2027年英国硕士"></textarea>
          <button :disabled="busy || !draft.trim()">{{ busy ? '发送中' : '发送' }}</button>
        </form>
      </section>

      <section class="tools-grid">
        <article class="tool-panel">
          <div class="panel-heading">
            <h2>院校知识库检索</h2>
            <span class="pill soft">已接入</span>
          </div>
          <p class="tool-note">检索已核验并带有来源信息的院校资料。</p>
          <div class="inline-form">
            <input v-model="searchQuery" placeholder="例如：英国商业分析硕士申请要求" />
            <button @click="searchKnowledge" :disabled="busy || !searchQuery.trim()">检索</button>
          </div>
          <div class="result-list">
            <article v-for="item in searchResults" :key="item.id || item.title" class="result-item">
              <strong>{{ item.title || '未命名结果' }}</strong>
              <span>score {{ item.score ?? '-' }}</span>
              <p>{{ item.content }}</p>
            </article>
          </div>
        </article>

        <article class="tool-panel">
          <div class="panel-heading">
            <h2>导入院校资料</h2>
              <span class="pill soft">人工审核入口</span>
          </div>
          <p class="tool-note">功能保留，但 V1 请勿把检索结果当作已核验的院校官方信息。</p>
          <label>
            <span>标题</span>
            <input v-model="docTitle" placeholder="例如：项目申请要求（待核验）" />
          </label>
          <label>
            <span>内容</span>
            <textarea v-model="docContent" rows="5" placeholder="输入知识库内容"></textarea>
          </label>
          <div class="actions">
            <button @click="submitKnowledge" :disabled="busy || !docTitle.trim() || !docContent.trim()">添加文档</button>
            <label class="file-button">
              上传文件
              <input type="file" accept=".txt,.md,.json" @change="handleUpload" />
            </label>
          </div>
        </article>
      </section>
    </section>
  </main>
</template>

<script setup>
import { computed, nextTick, onMounted, reactive, ref, watch } from 'vue'
import {
  addKnowledge,
  backendMeta,
  createInitialSettings,
  requestChat,
  requestHealth,
  requestKnowledgeStats,
  requestMonitor,
  requestSearch,
  saveSettings,
  uploadKnowledge
} from './lib/backends'

const settings = reactive(createInitialSettings())
const messages = ref([])
const draft = ref('')
const busy = ref(false)
const healthOk = ref(false)
const healthLabel = ref('未检查')
const statusText = ref('')
const knowledgeCount = ref('-')
const searchQuery = ref('英国商业分析硕士申请要求')
const searchResults = ref([])
const docTitle = ref('项目申请要求（待核验）')
const docContent = ref('V2 接入院校官方知识库后，在此导入带来源和更新时间的已核验资料。')
const messageList = ref(null)
const quickPrompts = [
  'Warwick项目申请要求是什么？',
  'Manchester项目的语言要求是什么？',
  '对比Warwick和Manchester的课程设置',
  '帮我制定2026申请时间规划',
  '帮我改进个人陈述结构'
]
const agentNames = {
  planning: 'Planning Agent',
  school: 'School Selection Agent',
  writing: 'Writing Agent',
  escalation: '专业支持'
}
const intentNames = {
  profile_assessment: '背景评估',
  school_selection: '选校研究',
  programme_comparison: '项目比较',
  application_requirements: '申请要求',
  application_timeline: '申请时间线',
  document_review: '申请材料审阅',
  personal_statement: 'Personal Statement',
  cv_review: '留学 CV',
  scholarship: '奖学金',
  visa: '签证',
  greeting: '问候与接待',
  escalation: '专业支持',
  other: '需要进一步澄清'
}

const currentBackend = computed(() => backendMeta(settings.backend, settings))
const docsUrl = computed(() => `${currentBackend.value.baseUrl}/docs`)
watch(
  () => settings.conversationId,
  () => persist()
)

onMounted(() => {
  checkHealth()
  loadStats()
})

function persist() {
  saveSettings(settings)
}

async function sendMessage() {
  const content = draft.value.trim()
  if (!content) return
  messages.value.push({ id: crypto.randomUUID(), role: 'user', content })
  draft.value = ''
  busy.value = true
  try {
    const response = await requestChat(settings.backend, settings, content)
    if (response.conversationId && !settings.conversationId) {
      settings.conversationId = response.conversationId
      persist()
    }
    const meta = response.escalated ? '已转专业支持' : agentLabel(response.primaryAgent)
    messages.value.push({
      id: crypto.randomUUID(),
      role: 'assistant',
      content: response.response,
      meta,
      route: response
    })
  } catch (error) {
    messages.value.push({
      id: crypto.randomUUID(),
      role: 'assistant',
      content: friendlyError(error),
      meta: '请求失败'
    })
  } finally {
    busy.value = false
    await nextTick()
    messageList.value?.scrollTo({ top: messageList.value.scrollHeight, behavior: 'smooth' })
  }
}

function agentLabel(agent) {
  return agentNames[agent] || '申请规划 Agent'
}

function intentLabel(intent) {
  return intentNames[intent] || intent || '需要进一步澄清'
}

function confidenceLabel(value) {
  const confidence = Math.max(0, Math.min(1, Number(value) || 0))
  return `${Math.round(confidence * 100)}%`
}

function latencyLabel(value) {
  const latency = Number(value) || 0
  return latency >= 1000 ? `${(latency / 1000).toFixed(1)} 秒` : `${Math.round(latency)} 毫秒`
}

function ragStatusLabel(status) {
  return ({ grounded: '已有官方资料支持', insufficient: '知识不足', disabled: '知识库未启用',
    out_of_scope_school: '该学校暂未收录', out_of_scope_intake: '该入学年份暂无资料',
    out_of_scope_topic: '主题超出范围', no_school: '通用问题', unsupported_intent: '无需院校资料',
    unavailable: '知识库暂不可用' })[status] || status || '未使用'
}

function documentTypeLabel(type) {
  return ({ programme_overview: '项目介绍', entry_requirements: '申请要求',
    language_requirements: '语言要求', curriculum: '课程设置' })[type] || type
}

function friendlyError(error) {
  const message = String(error?.message || '')
  if (message.includes('422')) return '提交的信息格式不正确，请检查问题内容、用户 ID 和会话 ID 后重试。'
  if (message.includes('503')) return 'UniPath 后端正在启动或暂时不可用，请稍后重试。'
  if (message.includes('504')) return '回答生成时间较长，网页等待超时了。请稍后重试；你的问题内容本身没有错误。'
  if (message.includes('Failed to fetch') || message.includes('NetworkError')) {
    return '暂时无法连接 UniPath 后端，请确认后端已启动，然后重试。'
  }
  return `请求没有成功：${message || '未知错误，请稍后重试。'}`
}

async function checkHealth() {
  try {
    const data = await requestHealth(settings.backend, settings)
    healthOk.value = data.status === 'ok'
    healthLabel.value = data.status || 'ok'
    statusText.value = JSON.stringify(data, null, 2)
  } catch (error) {
    healthOk.value = false
    healthLabel.value = '不可用'
    statusText.value = error.message
  }
}

async function loadStats() {
  try {
    const [stats, monitor] = await Promise.allSettled([
      requestKnowledgeStats(settings.backend, settings),
      requestMonitor(settings.backend, settings)
    ])
    if (stats.status === 'fulfilled') {
      knowledgeCount.value = stats.value.total_chunks ?? stats.value.totalChunks ?? '-'
    }
    if (monitor.status === 'fulfilled') {
      statusText.value = JSON.stringify(monitor.value, null, 2)
    }
  } catch (error) {
    statusText.value = error.message
  }
}

async function searchKnowledge() {
  busy.value = true
  try {
    const data = await requestSearch(settings.backend, settings, searchQuery.value, 5)
    searchResults.value = data.results || []
  } catch (error) {
    statusText.value = error.message
  } finally {
    busy.value = false
  }
}

async function submitKnowledge() {
  busy.value = true
  try {
    const data = await addKnowledge(settings.backend, settings, [
      { title: docTitle.value.trim(), content: docContent.value.trim() }
    ])
    statusText.value = JSON.stringify(data, null, 2)
    await loadStats()
  } catch (error) {
    statusText.value = error.message
  } finally {
    busy.value = false
  }
}

async function handleUpload(event) {
  const file = event.target.files?.[0]
  event.target.value = ''
  if (!file) return
  busy.value = true
  try {
    const data = await uploadKnowledge(settings.backend, settings, file)
    statusText.value = JSON.stringify(data, null, 2)
    await loadStats()
  } catch (error) {
    statusText.value = error.message
  } finally {
    busy.value = false
  }
}
</script>
