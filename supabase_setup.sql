-- MedScan AI — Supabase Table Setup
-- Run this SQL in: Supabase Dashboard → SQL Editor → New Query → paste → click "Run"

-- Patients table
CREATE TABLE IF NOT EXISTS patients (
    id BIGSERIAL PRIMARY KEY,
    patient_id TEXT UNIQUE NOT NULL,
    name TEXT NOT NULL,
    name_lower TEXT NOT NULL,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Predictions table
CREATE TABLE IF NOT EXISTS predictions (
    id BIGSERIAL PRIMARY KEY,
    patient_id TEXT NOT NULL,
    patient_name TEXT NOT NULL,
    disease TEXT NOT NULL,
    prediction TEXT NOT NULL,
    probability TEXT DEFAULT 'N/A',
    inputs JSONB DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Index for faster lookups
CREATE INDEX IF NOT EXISTS idx_predictions_patient ON predictions(patient_name);
CREATE INDEX IF NOT EXISTS idx_patients_name_lower ON patients(name_lower);

-- Enable Row Level Security (RLS) - required by Supabase
ALTER TABLE patients ENABLE ROW LEVEL SECURITY;
ALTER TABLE predictions ENABLE ROW LEVEL SECURITY;

-- Allow public read/write (for anon key access)
CREATE POLICY "Allow all on patients" ON patients FOR ALL USING (true) WITH CHECK (true);
CREATE POLICY "Allow all on predictions" ON predictions FOR ALL USING (true) WITH CHECK (true);
