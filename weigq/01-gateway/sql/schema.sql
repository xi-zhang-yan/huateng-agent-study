-- ============================================================
-- Agent Gateway 数据库建表脚本（MySQL 8.0+ / SQLite 兼容）
-- ============================================================

-- 请求主表：全生命周期的请求元数据
CREATE TABLE IF NOT EXISTS gw_request (
    id              VARCHAR(64)  NOT NULL PRIMARY KEY COMMENT '请求ID (req_xxx)',
    trace_id        VARCHAR(64)  NOT NULL COMMENT '分布式链路ID',
    task_id         VARCHAR(64)  DEFAULT NULL COMMENT '关联流式任务ID (resp_xxx)',
    protocol        VARCHAR(16)  NOT NULL COMMENT 'chat | responses',
    model_requested VARCHAR(64)  NOT NULL COMMENT '客户端请求的模型',
    model_used      VARCHAR(64)  DEFAULT NULL COMMENT '实际路由到的模型',
    stream          TINYINT(1)   NOT NULL DEFAULT 0 COMMENT '是否流式',
    status          VARCHAR(16)  NOT NULL DEFAULT 'running' COMMENT 'running|success|failed|cancelled',
    prompt_template VARCHAR(64)  DEFAULT NULL COMMENT '注入的提示词模板',
    input_tokens    INT          DEFAULT NULL,
    output_tokens   INT          DEFAULT NULL,
    latency_ms      INT          DEFAULT NULL COMMENT '总耗时毫秒',
    error_code      VARCHAR(32)  DEFAULT NULL,
    error_msg       TEXT         DEFAULT NULL,
    client_meta     JSON         DEFAULT NULL COMMENT '客户端 metadata',
    created_at      DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at      DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    INDEX idx_trace (trace_id),
    INDEX idx_task (task_id),
    INDEX idx_status_created (status, created_at),
    INDEX idx_model_used (model_used)
) COMMENT='网关请求主表';

-- 链路节点表：一次请求的各节点状态（prepare/prompt/route/invoke/validate/persist）
CREATE TABLE IF NOT EXISTS gw_trace_node (
    id          BIGINT       NOT NULL AUTO_INCREMENT PRIMARY KEY,
    trace_id   VARCHAR(64)  NOT NULL,
    request_id  VARCHAR(64)  NOT NULL,
    node_name   VARCHAR(32)  NOT NULL COMMENT '节点名',
    status      VARCHAR(16)  NOT NULL COMMENT 'start|ok|error|skip',
    model_id    VARCHAR(64)  DEFAULT NULL COMMENT '该节点涉及的模型',
    latency_ms  INT          DEFAULT NULL,
    detail      JSON         DEFAULT NULL,
    created_at  DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_trace (trace_id),
    INDEX idx_request (request_id),
    INDEX idx_node (node_name)
) COMMENT='链路节点表';

-- 流式任务事件表：用于断点续传 / 重放
CREATE TABLE IF NOT EXISTS gw_task_event (
    id          BIGINT       NOT NULL AUTO_INCREMENT PRIMARY KEY,
    task_id     VARCHAR(64)  NOT NULL,
    seq         INT          NOT NULL COMMENT '事件序号',
    event       VARCHAR(64)  NOT NULL COMMENT 'SSE事件类型',
    data        JSON         DEFAULT NULL,
    created_at  DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE KEY uk_task_seq (task_id, seq),
    INDEX idx_task (task_id)
) COMMENT='流式任务事件表';

-- 模型健康指标表：定期快照，用于运维分析
CREATE TABLE IF NOT EXISTS gw_model_metric (
    id          BIGINT       NOT NULL AUTO_INCREMENT PRIMARY KEY,
    model_id    VARCHAR(64)  NOT NULL,
    healthy     TINYINT(1)   NOT NULL DEFAULT 1,
    failures    INT          NOT NULL DEFAULT 0,
    success     INT          NOT NULL DEFAULT 0,
    total       INT          NOT NULL DEFAULT 0,
    latency_ms  FLOAT        NOT NULL DEFAULT 0,
    inflight    INT          NOT NULL DEFAULT 0,
    sampled_at  DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_model (model_id),
    INDEX idx_sampled (sampled_at)
) COMMENT='模型健康指标快照表';

-- 配置快照表：每次配置变更或定时快照
CREATE TABLE IF NOT EXISTS gw_config_snapshot (
    id          BIGINT       NOT NULL AUTO_INCREMENT PRIMARY KEY,
    version     VARCHAR(32)  NOT NULL,
    content     JSON         NOT NULL,
    created_at  DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_version (version)
) COMMENT='配置快照表';

-- ------------------------------------------------------------
-- SQLite 兼容说明：SQLite 不支持 JSON 类型（按 TEXT 处理）与
-- ON UPDATE CURRENT_TIMESTAMP；SQLAlchemy 建表时会自动适配，
-- 本脚本主要用于 MySQL 部署。SQLite 由应用层自动 create_all。
-- ------------------------------------------------------------
