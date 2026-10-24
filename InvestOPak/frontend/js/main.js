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
});
