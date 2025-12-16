-- 创建库
CREATE DATABASE IF NOT EXISTS tender_eval DEFAULT CHARACTER SET utf8mb4;
USE tender_eval;

-- 1) 原始页面存档（便于溯源与调试）
CREATE TABLE IF NOT EXISTS page_raw (
  id BIGINT PRIMARY KEY AUTO_INCREMENT,
  source_site      VARCHAR(100),
  page_url         TEXT,
  fetched_at       DATETIME,
  html             MEDIUMTEXT,
  UNIQUE KEY uk_src_url_time (source_site, page_url(255), fetched_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- 2) 解析后的项目主表（训练/评分都用它）
CREATE TABLE IF NOT EXISTS tender_parsed (
  id BIGINT PRIMARY KEY AUTO_INCREMENT,
  source_site      VARCHAR(100),
  notice_url       TEXT,
  notice_id_hash   CHAR(32),

  project_code     VARCHAR(100),
  plan_record_no   VARCHAR(100),
  project_name     VARCHAR(255),
  category         VARCHAR(100),
  region_province  VARCHAR(50),
  region_city      VARCHAR(50),
  buyer_name       VARCHAR(255),
  budget_cny       DECIMAL(20,4),
  method           VARCHAR(50),
  publish_date     DATE,
  deadline_date    DATE,

  desc_text        MEDIUMTEXT,
  created_at       TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  updated_at       TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,

  UNIQUE KEY uk_notice (notice_id_hash),
  KEY idx_region (region_province, region_city),
  KEY idx_dates (publish_date, deadline_date),
  FULLTEXT KEY ft_desc (desc_text)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- 3) 中标结果（若能抓到）
CREATE TABLE IF NOT EXISTS award_info (
  id BIGINT PRIMARY KEY AUTO_INCREMENT,
  notice_id_hash   CHAR(32),
  supplier_name    VARCHAR(255),
  award_amount_cny DECIMAL(20,4),
  award_date       DATE,
  competitors_cnt  INT,
  score_text       TEXT
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- 4) 内部标签（人工或规则标注）
CREATE TABLE IF NOT EXISTS label_internal (
  id BIGINT PRIMARY KEY AUTO_INCREMENT,
  notice_id_hash   CHAR(32),
  y_target         TINYINT,        -- 1 值得投 / 0 不值得
  y_reason         VARCHAR(255),
  margin_est       DECIMAL(10,4),
  created_at       TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  UNIQUE KEY uk_label (notice_id_hash)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- 5) 模型注册（追踪训练产物与指标）
CREATE TABLE IF NOT EXISTS model_registry (
  id BIGINT PRIMARY KEY AUTO_INCREMENT,
  model_name       VARCHAR(100),
  version          VARCHAR(50),
  trained_at       DATETIME,
  metrics_json     JSON,
  artifact_path    VARCHAR(300),
  notes            VARCHAR(255),
  UNIQUE KEY uk_model_ver (model_name, version)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- 6) 线上评分留痕
CREATE TABLE IF NOT EXISTS scoring_log (
  id BIGINT PRIMARY KEY AUTO_INCREMENT,
  notice_id_hash   CHAR(32),
  model_version    VARCHAR(50),
  base_score       DECIMAL(10,6),
  decision         VARCHAR(50),    -- go/hold/no
  llm_summary      MEDIUMTEXT,
  scored_at        DATETIME
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- 7) 视图：给 BI/报表用
CREATE OR REPLACE VIEW v_daily_intake AS
SELECT DATE(created_at) AS d, COUNT(*) AS new_items
FROM tender_parsed GROUP BY d;

CREATE OR REPLACE VIEW v_region_volume AS
SELECT region_province, COUNT(*) AS cnt, SUM(budget_cny) AS budget_sum
FROM tender_parsed GROUP BY region_province;
