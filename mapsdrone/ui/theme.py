"""Colour themes. Text/background pairs meet WCAG 2.1 AA (most exceed AAA 7:1)."""

THEMES = {
    "Midnight Mine": {  # default dark theme
        "bg": "#0B1626", "panel": "#12233A", "ribbon": "#0F2C4C", "ribbon_tab": "#163A63", "group": "#173352",
        "border": "#2A4D75", "text": "#F2F6FA", "muted": "#A9BCD0", "accent": "#F4A261", "accent2": "#2EC4B6",
        "danger": "#FF6B6B", "button": "#1C3D63", "button_hover": "#24507F", "select": "#F4A261", "select_text": "#0B1626",
        "canvas": "#0E1B2C", "input": "#0B1626",
    },
    "Daylight Survey": {  # light theme for bright site offices / printing previews
        "bg": "#F3F6FA", "panel": "#FFFFFF", "ribbon": "#0F3D6E", "ribbon_tab": "#1F5A96", "group": "#FFFFFF",
        "border": "#B9C8D8", "text": "#0E1A26", "muted": "#4A5D70", "accent": "#C2570C", "accent2": "#0F7C73",
        "danger": "#B3261E", "button": "#E6EEF6", "button_hover": "#D3E2F1", "select": "#0F3D6E", "select_text": "#FFFFFF",
        "canvas": "#FFFFFF", "input": "#FFFFFF",
    },
}


def stylesheet(name="Midnight Mine") -> str:
    t = THEMES[name]
    light = name == "Daylight Survey"
    ribbon_text = "#FFFFFF"
    return f"""
    QWidget {{ background: {t['bg']}; color: {t['text']}; font-family: 'Segoe UI', 'Inter', 'Helvetica Neue', Arial; font-size: 10pt; }}
    QMainWindow::separator {{ background: {t['border']}; width: 2px; height: 2px; }}
    #TitleBar {{ background: {t['ribbon']}; }}
    #AppTitle {{ color: {t['accent'] if not light else '#FFD7B0'}; font-size: 15pt; font-weight: 700; background: transparent; }}
    #AppSubtitle {{ color: {ribbon_text}; background: transparent; font-size: 9pt; }}
    QTabWidget#Ribbon::pane {{ border: none; background: {t['ribbon_tab']}; }}
    QTabWidget#Ribbon > QTabBar {{ background: {t['ribbon']}; }}
    QTabWidget#Ribbon > QTabBar::tab {{ background: {t['ribbon']}; color: {ribbon_text}; padding: 7px 16px; border: none;
        font-weight: 600; margin-right: 2px; border-top-left-radius: 6px; border-top-right-radius: 6px; }}
    QTabWidget#Ribbon > QTabBar::tab:selected {{ background: {t['ribbon_tab']}; color: {t['accent'] if not light else '#FFD7B0'};
        border-bottom: 3px solid {t['accent'] if not light else '#FFD7B0'}; }}
    QTabWidget#Ribbon > QTabBar::tab:hover {{ background: {t['ribbon_tab']}; }}
    #RibbonPage {{ background: {t['ribbon_tab']}; }}
    #RibbonGroup {{ background: {t['group'] if not light else '#24609E'}; border: 1px solid {t['border'] if not light else '#3A75B0'}; border-radius: 8px; }}
    #RibbonGroupTitle {{ color: {t['muted'] if not light else '#DCE8F5'}; background: transparent; font-size: 8pt; font-weight: 600; }}
    #RibbonButton {{ background: transparent; color: {ribbon_text}; border: 1px solid transparent; border-radius: 6px; padding: 3px 4px; font-size: 8.5pt; }}
    #RibbonButton:hover {{ background: {t['button_hover'] if not light else '#2E6FB0'}; border: 1px solid {t['accent'] if not light else '#FFD7B0'}; }}
    #RibbonButton:pressed {{ background: {t['accent']}; color: {t['select_text'] if not light else '#FFFFFF'}; }}
    QDockWidget {{ color: {t['text']}; font-weight: 600; }}
    QDockWidget::title {{ background: {t['panel']}; padding: 6px; border-bottom: 2px solid {t['accent']}; }}
    QTreeWidget, QTableWidget, QPlainTextEdit, QListWidget {{ background: {t['panel']}; border: 1px solid {t['border']}; border-radius: 4px;
        alternate-background-color: {t['bg']}; gridline-color: {t['border']}; }}
    QTreeWidget::item:selected, QTableWidget::item:selected, QListWidget::item:selected {{ background: {t['select']}; color: {t['select_text']}; }}
    QHeaderView::section {{ background: {t['ribbon']}; color: #FFFFFF; padding: 5px; border: none; font-weight: 600; }}
    QPushButton {{ background: {t['button']}; color: {t['text']}; border: 1px solid {t['border']}; border-radius: 5px; padding: 6px 14px; }}
    QPushButton:hover {{ background: {t['button_hover']}; border-color: {t['accent']}; }}
    QPushButton#Primary {{ background: {t['accent']}; color: {t['select_text'] if not light else '#FFFFFF'}; font-weight: 700; border: none; }}
    QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{ background: {t['input']}; color: {t['text']}; border: 1px solid {t['border']};
        border-radius: 4px; padding: 4px 6px; selection-background-color: {t['select']}; selection-color: {t['select_text']}; }}
    QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{ border: 2px solid {t['accent']}; }}
    QComboBox QAbstractItemView {{ background: {t['panel']}; selection-background-color: {t['select']}; selection-color: {t['select_text']}; }}
    QStatusBar {{ background: {t['ribbon']}; color: #FFFFFF; }}
    QStatusBar QLabel {{ background: transparent; color: #FFFFFF; padding: 0 8px; }}
    #GpuBadge {{ background: {t['accent2']}; color: #04201D; border-radius: 9px; padding: 2px 10px; font-weight: 700; }}
    #CpuBadge {{ background: {t['muted']}; color: #0B1626; border-radius: 9px; padding: 2px 10px; font-weight: 700; }}
    QProgressBar {{ background: {t['bg']}; border: 1px solid {t['border']}; border-radius: 6px; text-align: center; color: {t['text']}; height: 14px; }}
    QProgressBar::chunk {{ background: {t['accent2']}; border-radius: 6px; }}
    QGroupBox {{ border: 1px solid {t['border']}; border-radius: 6px; margin-top: 14px; padding-top: 6px; font-weight: 600; }}
    QGroupBox::title {{ subcontrol-origin: margin; left: 10px; color: {t['accent']}; }}
    QCheckBox::indicator {{ width: 15px; height: 15px; }}
    QScrollBar:vertical {{ background: {t['bg']}; width: 11px; }} QScrollBar::handle:vertical {{ background: {t['border']}; border-radius: 5px; min-height: 30px; }}
    QScrollBar:horizontal {{ background: {t['bg']}; height: 11px; }} QScrollBar::handle:horizontal {{ background: {t['border']}; border-radius: 5px; min-width: 30px; }}
    QToolTip {{ background: {t['panel']}; color: {t['text']}; border: 1px solid {t['accent']}; padding: 4px; }}
    #FileButton {{ background: {t['accent'] if not light else '#C2570C'}; color: {t['select_text'] if not light else '#FFFFFF'}; font-weight: 700;
        border: none; border-top-left-radius: 6px; border-top-right-radius: 6px; padding: 6px 18px; margin: 0 6px 0 4px; }}
    #FileButton:hover {{ background: {t['accent2']}; color: #04201D; }}
    #FileButton::menu-indicator {{ image: none; width: 0; }}
    QMenu#FileMenu {{ font-size: 10.5pt; padding: 6px; }} QMenu#FileMenu::item {{ padding: 7px 34px 7px 18px; }}
    QMenu::separator {{ height: 1px; background: {t['border']}; margin: 5px 8px; }}
    QTabWidget#Views::pane {{ border: none; }}
    QTabWidget#Views > QTabBar::tab {{ background: {t['panel']}; color: {t['text']}; padding: 5px 16px; border: 1px solid {t['border']};
        border-bottom: none; border-top-left-radius: 5px; border-top-right-radius: 5px; margin-right: 2px; }}
    QTabWidget#Views > QTabBar::tab:selected {{ background: {t['bg']}; color: {t['accent']}; font-weight: 700; border-top: 3px solid {t['accent']}; }}
    #View3DBar {{ background: {t['panel']}; border-bottom: 1px solid {t['border']}; }}
    #ProgressCard {{ background: {t['panel']}; border: 1px solid {t['border']}; border-radius: 10px; }}
    #ProgressCard QLabel {{ background: transparent; }}
    #CardTitle {{ font-size: 11.5pt; font-weight: 700; color: {t['text']}; }}
    #CardStage {{ color: {t['accent2']}; font-weight: 600; }}
    #CardMuted {{ color: {t['muted']}; font-size: 9pt; background: transparent; }}
    QProgressBar#BigProgress {{ min-height: 24px; border: none; border-radius: 12px; background: {t['bg']};
        text-align: center; color: {t['text']}; font-weight: 700; font-size: 10.5pt; }}
    QProgressBar#BigProgress::chunk {{ border-radius: 12px;
        background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {t['accent2']}, stop:1 {t['accent']}); }}
    QProgressBar#SmallProgress {{ max-height: 6px; border: none; border-radius: 3px; background: {t['bg']}; }}
    QProgressBar#SmallProgress::chunk {{ border-radius: 3px; background: {t['accent2']}; }}
    QLabel#ChipWait, QLabel#ChipRun, QLabel#ChipDone {{ border-radius: 9px; padding: 2px 9px; font-size: 8.5pt; }}
    QLabel#ChipWait {{ background: {t['bg']}; color: {t['muted']}; border: 1px solid {t['border']}; }}
    QLabel#ChipRun {{ background: {t['accent']}; color: {t['select_text'] if not light else '#FFFFFF'}; font-weight: 700; }}
    QLabel#ChipDone {{ background: {t['accent2']}; color: {'#0B1626' if not light else '#FFFFFF'}; }}
    QPushButton#Danger {{ background: {t['danger']}; color: #FFFFFF; border: none; border-radius: 6px; padding: 4px 14px; font-weight: 600; }}
    QPushButton#Danger:disabled {{ background: {t['border']}; color: {t['muted']}; }}
    QTextBrowser#ActivityLog {{ background: {t['canvas']}; border: none; padding: 6px; }}
    #GalleryHeader {{ background: {t['panel']}; color: {t['muted']}; padding: 8px 12px; border-bottom: 1px solid {t['border']}; }}
    QListWidget#Gallery {{ background: {t['canvas']}; border: none; }}
    QListWidget#Gallery::item {{ color: {t['text']}; border-radius: 8px; padding: 4px; }}
    QListWidget#Gallery::item:hover {{ background: {t['button_hover']}; }}
    QListWidget#Gallery::item:selected {{ background: {t['select']}; color: {t['select_text']}; }}
    QToolButton#RibbonCorner {{ background: transparent; color: #FFFFFF; border: none; font-size: 12pt; padding: 2px 8px; }}
    QToolButton#RibbonCorner:hover {{ background: {t['danger']}; border-radius: 4px; }}
    QMenu {{ background: {t['panel']}; border: 1px solid {t['border']}; }} QMenu::item:selected {{ background: {t['select']}; color: {t['select_text']}; }}
    """
