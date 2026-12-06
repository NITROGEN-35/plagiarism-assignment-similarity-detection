-- MySQL 8.0.16+
-- Create the database separately before importing this schema.

CREATE TABLE users (
    id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,

    full_name VARCHAR(150) NOT NULL,
    email VARCHAR(254) NOT NULL,
    password_hash VARCHAR(255) NOT NULL,

    role ENUM('student', 'instructor')
        NOT NULL DEFAULT 'student',

    is_active BOOLEAN NOT NULL DEFAULT TRUE,

    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
        ON UPDATE CURRENT_TIMESTAMP,

    UNIQUE KEY uq_users_email (email),
    INDEX idx_users_role_active (role, is_active),

    CONSTRAINT chk_users_name
        CHECK (CHAR_LENGTH(TRIM(full_name)) > 0)
) ENGINE=InnoDB
  DEFAULT CHARSET=utf8mb4
  COLLATE=utf8mb4_0900_ai_ci;

CREATE TABLE documents (
    id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,

    uploaded_by BIGINT UNSIGNED NOT NULL,

    title VARCHAR(255) NOT NULL,
    original_filename VARCHAR(255) NOT NULL,
    stored_filename VARCHAR(255) NOT NULL,

    file_type ENUM('txt', 'pdf', 'docx') NOT NULL,

    content LONGTEXT NOT NULL,
    normalized_content LONGTEXT NOT NULL,

    content_hash CHAR(64)
        CHARACTER SET ascii COLLATE ascii_bin NOT NULL,

    word_count INT UNSIGNED NOT NULL DEFAULT 0,

    embedding_path VARCHAR(512) NULL,

    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,

    UNIQUE KEY uq_documents_stored_filename (stored_filename),

    INDEX idx_documents_uploaded_by_created
        (uploaded_by, created_at),

    INDEX idx_documents_content_hash (content_hash),

    CONSTRAINT fk_documents_uploaded_by
        FOREIGN KEY (uploaded_by)
        REFERENCES users(id)
        ON UPDATE RESTRICT
        ON DELETE RESTRICT,

    CONSTRAINT chk_documents_title
        CHECK (CHAR_LENGTH(TRIM(title)) > 0),

    CONSTRAINT chk_documents_word_count
        CHECK (word_count > 0)
) ENGINE=InnoDB
  DEFAULT CHARSET=utf8mb4
  COLLATE=utf8mb4_0900_ai_ci;

CREATE TABLE checks (
    id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,

    document_id BIGINT UNSIGNED NOT NULL,
    initiated_by BIGINT UNSIGNED NOT NULL,

    -- DOCUMENT SIMILARITY RESULTS
    similarity_status ENUM(
        'pending',
        'processing',
        'completed',
        'failed',
        'unavailable'
    ) NOT NULL DEFAULT 'pending',

    lexical_score DECIMAL(7,6) NULL,
    semantic_score DECIMAL(7,6) NULL,
    overall_similarity_score DECIMAL(7,6) NULL,

    similarity_risk_level ENUM(
        'low',
        'moderate',
        'high',
        'very_high'
    ) NULL,

    semantic_status ENUM(
        'not_run',
        'available',
        'unavailable'
    ) NOT NULL DEFAULT 'not_run',

    analysis_method ENUM(
        'lexical_only',
        'lexical_semantic'
    ) NULL,

    compared_count INT UNSIGNED NOT NULL DEFAULT 0,

    -- AI-WRITTEN LIKELIHOOD RESULTS
    ai_status ENUM(
        'pending',
        'processing',
        'completed',
        'failed',
        'unavailable'
    ) NOT NULL DEFAULT 'pending',

    ai_likelihood_percentage DECIMAL(5,2) NULL,

    ai_model_version VARCHAR(100) NULL,

    ai_flagged_sentence_count INT UNSIGNED
        NOT NULL DEFAULT 0,

    ai_flagged_paragraph_count INT UNSIGNED
        NOT NULL DEFAULT 0,

    ai_analyzed_sentence_count INT UNSIGNED
        NOT NULL DEFAULT 0,

    ai_sentence_results JSON NULL,
    ai_paragraph_results JSON NULL,

    ai_error_message VARCHAR(500) NULL,

    -- COMMON REPORT INFORMATION
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,

    similarity_completed_at TIMESTAMP NULL,
    ai_completed_at TIMESTAMP NULL,

    INDEX idx_checks_document_created
        (document_id, created_at),

    INDEX idx_checks_initiated_by_created
        (initiated_by, created_at),

    INDEX idx_checks_similarity_status
        (similarity_status),

    INDEX idx_checks_ai_status
        (ai_status),

    CONSTRAINT fk_checks_document
        FOREIGN KEY (document_id)
        REFERENCES documents(id)
        ON UPDATE RESTRICT
        ON DELETE RESTRICT,

    CONSTRAINT fk_checks_initiated_by
        FOREIGN KEY (initiated_by)
        REFERENCES users(id)
        ON UPDATE RESTRICT
        ON DELETE RESTRICT,

    CONSTRAINT chk_checks_lexical
        CHECK (
            lexical_score IS NULL OR
            lexical_score BETWEEN 0 AND 1
        ),

    CONSTRAINT chk_checks_semantic
        CHECK (
            semantic_score IS NULL OR
            semantic_score BETWEEN 0 AND 1
        ),

    CONSTRAINT chk_checks_overall_similarity
        CHECK (
            overall_similarity_score IS NULL OR
            overall_similarity_score BETWEEN 0 AND 1
        ),

    CONSTRAINT chk_checks_ai_percentage
        CHECK (
            ai_likelihood_percentage IS NULL OR
            ai_likelihood_percentage BETWEEN 0 AND 100
        )
) ENGINE=InnoDB
  DEFAULT CHARSET=utf8mb4
  COLLATE=utf8mb4_0900_ai_ci;

CREATE TABLE matches (
    id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,

    check_id BIGINT UNSIGNED NOT NULL,
    matched_document_id BIGINT UNSIGNED NOT NULL,

    rank_position SMALLINT UNSIGNED NOT NULL,

    lexical_score DECIMAL(7,6) NOT NULL,
    semantic_score DECIMAL(7,6) NULL,
    overall_score DECIMAL(7,6) NOT NULL,

    overlap_submission DECIMAL(7,6) NULL,
    overlap_matched DECIMAL(7,6) NULL,

    matched_phrases JSON NOT NULL,
    spans_submission JSON NOT NULL,
    spans_matched JSON NOT NULL,

    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,

    UNIQUE KEY uq_matches_check_document
        (check_id, matched_document_id),

    UNIQUE KEY uq_matches_check_rank
        (check_id, rank_position),

    INDEX idx_matches_matched_document
        (matched_document_id),

    INDEX idx_matches_check_score
        (check_id, overall_score),

    CONSTRAINT fk_matches_check
        FOREIGN KEY (check_id)
        REFERENCES checks(id)
        ON UPDATE RESTRICT
        ON DELETE CASCADE,

    CONSTRAINT fk_matches_document
        FOREIGN KEY (matched_document_id)
        REFERENCES documents(id)
        ON UPDATE RESTRICT
        ON DELETE RESTRICT,

    CONSTRAINT chk_matches_lexical
        CHECK (lexical_score BETWEEN 0 AND 1),

    CONSTRAINT chk_matches_semantic
        CHECK (
            semantic_score IS NULL OR
            semantic_score BETWEEN 0 AND 1
        ),

    CONSTRAINT chk_matches_overall
        CHECK (overall_score BETWEEN 0 AND 1),

    CONSTRAINT chk_matches_overlap_submission
        CHECK (
            overlap_submission IS NULL OR
            overlap_submission BETWEEN 0 AND 1
        ),

    CONSTRAINT chk_matches_overlap_matched
        CHECK (
            overlap_matched IS NULL OR
            overlap_matched BETWEEN 0 AND 1
        )
) ENGINE=InnoDB
  DEFAULT CHARSET=utf8mb4
  COLLATE=utf8mb4_0900_ai_ci;