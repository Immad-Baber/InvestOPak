-- ==============================================================================
-- InvestOPak Row Level Security (RLS) Policies
-- Designed for Supabase Auth / PostgreSQL Multi-Tenant Security
-- ==============================================================================
-- In Supabase Auth, client requests execute with auth.uid() pointing to the
-- authenticated user's UUID. These policies ensure strict user data isolation.
-- ==============================================================================

BEGIN;

-- 1. Enable RLS on User/Application Tables
ALTER TABLE app.users ENABLE ROW LEVEL SECURITY;
ALTER TABLE app.investment_preferences ENABLE ROW LEVEL SECURITY;
ALTER TABLE app.watchlists ENABLE ROW LEVEL SECURITY;
ALTER TABLE app.watchlist_items ENABLE ROW LEVEL SECURITY;
ALTER TABLE app.portfolios ENABLE ROW LEVEL SECURITY;
ALTER TABLE app.portfolio_transactions ENABLE ROW LEVEL SECURITY;
ALTER TABLE app.documents ENABLE ROW LEVEL SECURITY;
ALTER TABLE app.user_decisions ENABLE ROW LEVEL SECURITY;
ALTER TABLE quant.analysis_runs ENABLE ROW LEVEL SECURITY;

-- 2. Policies for app.users
-- Users can only view and update their own profile
CREATE POLICY users_view_own
    ON app.users FOR SELECT
    USING (auth.uid() = user_id OR auth.uid()::text = auth_subject);

CREATE POLICY users_update_own
    ON app.users FOR UPDATE
    USING (auth.uid() = user_id OR auth.uid()::text = auth_subject)
    WITH CHECK (auth.uid() = user_id OR auth.uid()::text = auth_subject);

-- 3. Policies for app.investment_preferences
CREATE POLICY preferences_user_isolation
    ON app.investment_preferences FOR ALL
    USING (auth.uid() = user_id)
    WITH CHECK (auth.uid() = user_id);

-- 4. Policies for app.watchlists and app.watchlist_items
CREATE POLICY watchlists_user_isolation
    ON app.watchlists FOR ALL
    USING (auth.uid() = user_id)
    WITH CHECK (auth.uid() = user_id);

CREATE POLICY watchlist_items_user_isolation
    ON app.watchlist_items FOR ALL
    USING (
        EXISTS (
            SELECT 1 FROM app.watchlists w
            WHERE w.watchlist_id = watchlist_items.watchlist_id
              AND w.user_id = auth.uid()
        )
    )
    WITH CHECK (
        EXISTS (
            SELECT 1 FROM app.watchlists w
            WHERE w.watchlist_id = watchlist_items.watchlist_id
              AND w.user_id = auth.uid()
        )
    );

-- 5. Policies for app.portfolios and app.portfolio_transactions
CREATE POLICY portfolios_user_isolation
    ON app.portfolios FOR ALL
    USING (auth.uid() = user_id)
    WITH CHECK (auth.uid() = user_id);

CREATE POLICY transactions_user_isolation
    ON app.portfolio_transactions FOR ALL
    USING (
        EXISTS (
            SELECT 1 FROM app.portfolios p
            WHERE p.portfolio_id = portfolio_transactions.portfolio_id
              AND p.user_id = auth.uid()
        )
    )
    WITH CHECK (
        EXISTS (
            SELECT 1 FROM app.portfolios p
            WHERE p.portfolio_id = portfolio_transactions.portfolio_id
              AND p.user_id = auth.uid()
        )
    );

-- 6. Policies for app.documents
CREATE POLICY documents_user_isolation
    ON app.documents FOR ALL
    USING (auth.uid() = user_id)
    WITH CHECK (auth.uid() = user_id);

-- 7. Policies for quant.analysis_runs (User specific runs)
CREATE POLICY analysis_runs_user_isolation
    ON quant.analysis_runs FOR SELECT
    USING (user_id IS NULL OR auth.uid() = user_id);

CREATE POLICY analysis_runs_insert_user
    ON quant.analysis_runs FOR INSERT
    WITH CHECK (user_id IS NULL OR auth.uid() = user_id);

-- 8. Public Read-Only Access for Reference & Market Data
-- Market data is publicly accessible for reading to all authenticated/anon roles:
ALTER TABLE market.stocks ENABLE ROW LEVEL SECURITY;
ALTER TABLE market.price_bars ENABLE ROW LEVEL SECURITY;
ALTER TABLE market.data_sources ENABLE ROW LEVEL SECURITY;
ALTER TABLE market.corporate_actions ENABLE ROW LEVEL SECURITY;
ALTER TABLE market.financial_statements ENABLE ROW LEVEL SECURITY;
ALTER TABLE research.news_articles ENABLE ROW LEVEL SECURITY;
ALTER TABLE research.article_stock_links ENABLE ROW LEVEL SECURITY;

CREATE POLICY market_stocks_public_read ON market.stocks FOR SELECT USING (true);
CREATE POLICY market_price_bars_public_read ON market.price_bars FOR SELECT USING (true);
CREATE POLICY market_sources_public_read ON market.data_sources FOR SELECT USING (true);
CREATE POLICY market_corp_actions_public_read ON market.corporate_actions FOR SELECT USING (true);
CREATE POLICY market_financials_public_read ON market.financial_statements FOR SELECT USING (true);
CREATE POLICY research_news_public_read ON research.news_articles FOR SELECT USING (true);
CREATE POLICY research_links_public_read ON research.article_stock_links FOR SELECT USING (true);

COMMIT;
