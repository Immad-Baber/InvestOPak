// InvestOPak Core JavaScript - Theme, Navigation & Collapsible Sidebar

// Immediate execution to prevent flash of uncollapsed sidebar if previously saved
(function() {
    try {
        const isSidebarCollapsed = localStorage.getItem('investopak_sidebar_collapsed') === 'true';
        if (isSidebarCollapsed && document.body) {
            document.body.classList.add('sidebar-collapsed');
        }
    } catch (e) {
        console.warn('Could not read sidebar preference from localStorage', e);
    }
})();

function toggleSidebar() {
    document.body.classList.toggle('sidebar-collapsed');
    const collapsed = document.body.classList.contains('sidebar-collapsed');
    try {
        localStorage.setItem('investopak_sidebar_collapsed', collapsed ? 'true' : 'false');
    } catch (e) {}
    
    // Trigger window resize event after transition so charts (Lightweight Charts, etc.) resize cleanly
    setTimeout(() => {
        window.dispatchEvent(new Event('resize'));
    }, 280);
}
window.toggleSidebar = toggleSidebar;

// Global click delegation for sidebar toggle: 100% reliable across all static & dynamic markup
document.addEventListener('click', (e) => {
    const toggleBtn = e.target.closest('#nav-sidebar-toggle, .nav-sidebar-toggle');
    if (toggleBtn) {
        e.preventDefault();
        e.stopPropagation();
        toggleSidebar();
    }
});

document.addEventListener('DOMContentLoaded', () => {
    // 1. Re-verify sidebar state on DOM ready
    const isSidebarCollapsed = localStorage.getItem('investopak_sidebar_collapsed') === 'true';
    if (isSidebarCollapsed) {
        document.body.classList.add('sidebar-collapsed');
    }

    // 2. Ensure top-nav has the toggle button if not already present in static HTML
    const topNav = document.querySelector('.top-nav');
    if (topNav) {
        let toggleBtn = topNav.querySelector('.nav-sidebar-toggle, #nav-sidebar-toggle');
        if (!toggleBtn) {
            toggleBtn = document.createElement('button');
            toggleBtn.className = 'nav-sidebar-toggle';
            toggleBtn.id = 'nav-sidebar-toggle';
            toggleBtn.type = 'button';
            toggleBtn.title = 'Toggle Navigation Menu';
            toggleBtn.setAttribute('aria-label', 'Toggle Navigation Menu');
            toggleBtn.innerHTML = '<i class="fas fa-bars"></i>';
            
            const topNavLeft = topNav.querySelector('.top-nav-left');
            if (topNavLeft) {
                topNavLeft.insertBefore(toggleBtn, topNavLeft.firstChild);
            } else {
                const searchBar = topNav.querySelector('.search-bar');
                if (searchBar) {
                    const wrapper = document.createElement('div');
                    wrapper.className = 'top-nav-left';
                    searchBar.parentNode.insertBefore(wrapper, searchBar);
                    wrapper.appendChild(toggleBtn);
                    wrapper.appendChild(searchBar);
                } else {
                    const firstChild = topNav.firstElementChild;
                    if (firstChild) topNav.insertBefore(toggleBtn, firstChild);
                    else topNav.appendChild(toggleBtn);
                }
            }
        }
    }

    // 3. Remove any old legacy collapse buttons inside sidebar
    document.querySelectorAll('.sidebar-collapse-btn, #sidebar-toggle-btn').forEach(btn => btn.remove());

    // 4. Theme Toggle (defensive & safe)
    const themeToggle = document.getElementById('theme-toggle');
    if (themeToggle) {
        const icon = themeToggle.querySelector('i');
        const savedTheme = localStorage.getItem('theme');
        const systemPrefersDark = window.matchMedia('(prefers-color-scheme: dark)').matches;
        
        function updateIcon(isDark) {
            if (!icon) return;
            if (isDark) {
                icon.classList.remove('fa-moon');
                icon.classList.add('fa-sun');
            } else {
                icon.classList.remove('fa-sun');
                icon.classList.add('fa-moon');
            }
        }

        if (savedTheme === 'dark' || (!savedTheme && systemPrefersDark)) {
            document.documentElement.setAttribute('data-theme', 'dark');
            updateIcon(true);
        } else {
            document.documentElement.setAttribute('data-theme', 'light');
            updateIcon(false);
        }

        themeToggle.addEventListener('click', () => {
            const currentTheme = document.documentElement.getAttribute('data-theme');
            const isDark = currentTheme === 'dark';
            if (isDark) {
                document.documentElement.setAttribute('data-theme', 'light');
                localStorage.setItem('theme', 'light');
                updateIcon(false);
            } else {
                document.documentElement.setAttribute('data-theme', 'dark');
                localStorage.setItem('theme', 'dark');
                updateIcon(true);
            }
        });
    }

    // 5. FAQ Accordion Logic
    const faqItems = document.querySelectorAll('.faq-item');
    faqItems.forEach(item => {
        const question = item.querySelector('.faq-question');
        if (question) {
            question.addEventListener('click', () => {
                faqItems.forEach(otherItem => {
                    if (otherItem !== item) {
                        otherItem.classList.remove('active');
                        const oIcon = otherItem.querySelector('i');
                        if (oIcon) oIcon.classList.replace('fa-minus', 'fa-plus');
                    }
                });
                item.classList.toggle('active');
                const iIcon = item.querySelector('i');
                if (iIcon) {
                    if (item.classList.contains('active')) {
                        iIcon.classList.replace('fa-plus', 'fa-minus');
                    } else {
                        iIcon.classList.replace('fa-minus', 'fa-plus');
                    }
                }
            });
        }
    });

    // 6. Sidebar active link logic
    const sidebarLinks = document.querySelectorAll('.sidebar-nav a');
    sidebarLinks.forEach(link => {
        link.addEventListener('click', function(e) {
            if (this.getAttribute('href') === '#') {
                e.preventDefault();
                sidebarLinks.forEach(l => l.classList.remove('active'));
                this.classList.add('active');
            }
        });
    });

    // 7. Guest-friendly Navbar, Profile & Settings Authentication Hydration (/api/auth/me)
    if (!window.__investopakAuthHydrated) {
        window.__investopakAuthHydrated = true;

        function renderAuthUI(user) {
            const existingNavAuth = document.querySelector('.top-nav .user-profile, .top-nav .nav-auth-guest, .top-nav .nav-auth-user');
            if (existingNavAuth) {
                if (!user) {
                    const guestWrap = document.createElement('div');
                    guestWrap.className = 'nav-auth-guest';
                    guestWrap.style.cssText = 'display:inline-flex;align-items:center;gap:0.45rem;';
                    guestWrap.innerHTML =
                        '<a href="login.html" class="btn btn-outline" style="padding:0.32rem 0.72rem;font-size:0.8rem;text-decoration:none;">Sign In</a>' +
                        '<a href="signup.html" class="btn btn-primary" style="padding:0.32rem 0.78rem;font-size:0.8rem;text-decoration:none;">Sign Up</a>';
                    existingNavAuth.replaceWith(guestWrap);
                } else {
                    const wrapper = document.createElement('div');
                    wrapper.className = 'nav-auth-user';
                    wrapper.style.cssText = 'position:relative;display:inline-flex;align-items:center;';

                    const trigger = document.createElement('button');
                    trigger.type = 'button';
                    trigger.className = 'user-profile';
                    trigger.style.cssText = 'background:transparent;border:none;cursor:pointer;padding:0.2rem 0.45rem;display:inline-flex;align-items:center;gap:0.5rem;color:var(--text-primary);font:inherit;';

                    const av = document.createElement('div');
                    av.className = 'avatar';
                    av.textContent = user.initials || 'IN';

                    const nameSpan = document.createElement('span');
                    nameSpan.textContent = user.full_name || user.email;

                    const chev = document.createElement('i');
                    chev.className = 'fas fa-chevron-down';
                    chev.style.cssText = 'font-size:0.65rem;color:var(--text-muted);';

                    trigger.appendChild(av);
                    trigger.appendChild(nameSpan);
                    trigger.appendChild(chev);

                    const menu = document.createElement('div');
                    menu.style.cssText =
                        'display:none;position:absolute;top:calc(100% + 8px);right:0;min-width:220px;' +
                        'background:var(--bg-secondary);border:1px solid var(--border-color);border-radius:10px;' +
                        'box-shadow:0 10px 25px rgba(15,23,42,0.16);padding:0.5rem;z-index:1200;';

                    const headerDiv = document.createElement('div');
                    headerDiv.style.cssText = 'padding:0.45rem 0.6rem 0.6rem;border-bottom:1px solid var(--border-color);margin-bottom:0.35rem;';
                    const hName = document.createElement('div');
                    hName.style.cssText = 'font-size:0.82rem;font-weight:700;color:var(--text-primary);';
                    hName.textContent = user.full_name || 'Investor';
                    const hEmail = document.createElement('div');
                    hEmail.style.cssText = 'font-size:0.72rem;color:var(--text-muted);word-break:break-all;';
                    hEmail.textContent = user.email || '';
                    headerDiv.appendChild(hName);
                    headerDiv.appendChild(hEmail);

                    const profLink = document.createElement('a');
                    profLink.href = 'profile.html';
                    profLink.style.cssText = 'display:flex;align-items:center;gap:0.5rem;padding:0.45rem 0.6rem;border-radius:6px;font-size:0.8rem;color:var(--text-primary);text-decoration:none;';
                    profLink.innerHTML = '<i class="fas fa-user-circle" style="color:var(--accent-primary);"></i> My Profile';

                    const logoutBtn = document.createElement('button');
                    logoutBtn.type = 'button';
                    logoutBtn.style.cssText = 'width:100%;display:flex;align-items:center;gap:0.5rem;padding:0.45rem 0.6rem;border-radius:6px;font-size:0.8rem;color:#ef4444;background:transparent;border:none;cursor:pointer;text-align:left;font-weight:600;';
                    logoutBtn.innerHTML = '<i class="fas fa-right-from-bracket"></i> Sign Out';
                    logoutBtn.addEventListener('click', async () => {
                        try {
                            await fetch('/api/auth/logout', { method: 'POST', credentials: 'same-origin' });
                        } catch (_) {}
                        try { sessionStorage.removeItem('investopak_auth_user'); } catch (_) {}
                        window.location.reload();
                    });

                    menu.appendChild(headerDiv);
                    menu.appendChild(profLink);
                    menu.appendChild(logoutBtn);

                    trigger.addEventListener('click', (ev) => {
                        ev.stopPropagation();
                        menu.style.display = menu.style.display === 'block' ? 'none' : 'block';
                    });
                    document.addEventListener('click', () => {
                        menu.style.display = 'none';
                    });

                    wrapper.appendChild(trigger);
                    wrapper.appendChild(menu);
                    existingNavAuth.replaceWith(wrapper);
                }
            }

            // Hydrate profile.html if present
            const profAvatar = document.getElementById('profile-avatar');
            const profName = document.getElementById('profile-name');
            const profEmail = document.getElementById('profile-email');
            const profBadge = document.getElementById('profile-badge');
            const profActions = document.getElementById('profile-actions');
            if (profName && profEmail) {
                if (user) {
                    if (profAvatar) profAvatar.textContent = user.initials || 'IN';
                    profName.textContent = user.full_name || 'Investor';
                    profEmail.textContent = user.email || '';
                    if (profBadge) profBadge.textContent = user.investor_profile || 'Retail Investor';
                    if (profActions) {
                        profActions.innerHTML =
                            '<button type="button" id="profile-signout-btn" class="btn btn-secondary btn-sm">' +
                            '<i class="fas fa-arrow-right-from-bracket"></i> Sign Out</button>';
                        const signOutBtn = document.getElementById('profile-signout-btn');
                        if (signOutBtn) {
                            signOutBtn.addEventListener('click', async () => {
                                try {
                                    await fetch('/api/auth/logout', { method: 'POST', credentials: 'same-origin' });
                                } catch (_) {}
                                try { sessionStorage.removeItem('investopak_auth_user'); } catch (_) {}
                                window.location.href = 'login.html';
                            });
                        }
                    }
                } else {
                    if (profAvatar) profAvatar.textContent = 'G';
                    profName.textContent = 'Guest Investor';
                    profEmail.textContent = 'Sign in or create an account to save your profile and preferences.';
                    if (profBadge) profBadge.textContent = 'Guest Session';
                    if (profActions) {
                        profActions.innerHTML =
                            '<a href="login.html" class="btn btn-primary btn-sm" style="margin-right:0.5rem;">Sign In</a>' +
                            '<a href="signup.html" class="btn btn-secondary btn-sm">Create Account</a>';
                    }
                }
            }

            // Hydrate settings.html account fields if present
            const setName = document.getElementById('settings-account-name');
            const setEmail = document.getElementById('settings-account-email');
            if (setName && setEmail) {
                setName.value = user ? (user.full_name || '') : 'Guest Session';
                setEmail.value = user ? (user.email || '') : 'Not signed in';
            }
        }

        // Fast paint from sessionStorage if available, then verify authoritative session with /api/auth/me
        try {
            const cached = sessionStorage.getItem('investopak_auth_user');
            if (cached) {
                const parsed = JSON.parse(cached);
                if (parsed && parsed.email) renderAuthUI(parsed);
            }
        } catch (_) {}

        (async function hydrateAuthFromServer() {
            let user = null;
            try {
                const res = await fetch('/api/auth/me', {
                    method: 'GET',
                    credentials: 'same-origin',
                    cache: 'no-store',
                    headers: { 'Accept': 'application/json' },
                });
                if (res.ok) {
                    const data = await res.json();
                    if (data && data.authenticated && data.user) {
                        user = data.user;
                    }
                }
            } catch (_) {}

            try {
                if (user) sessionStorage.setItem('investopak_auth_user', JSON.stringify(user));
                else sessionStorage.removeItem('investopak_auth_user');
            } catch (_) {}

            renderAuthUI(user);
        })();
    }
});
