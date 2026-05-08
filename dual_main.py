import sys
import sqlite3
import json
import hashlib
from datetime import datetime, timedelta
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification, AutoModel

from PyQt5 import QtWidgets as qtw
from PyQt5 import QtCore as qtc
from PyQt5 import QtGui as qtg

import matplotlib.pyplot as plt

from embedding_memory import EmbeddingMemory

# ------------------- ЗАГРУЗКА МОДЕЛЕЙ -------------------
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print("=" * 50)
print("Загрузка моделей...")
print("=" * 50)

# 1. Русская модель (дообученная)
model_ru_available = False
processor_ru = None
model_ru = None
embedder_ru = None

MODEL_RU_PATH = Path("russian_food_model_final")
if MODEL_RU_PATH.exists():
    try:
        print("1. Загрузка русской модели (AlfaFood)...")
        processor_ru = AutoImageProcessor.from_pretrained(str(MODEL_RU_PATH))
        model_ru = AutoModelForImageClassification.from_pretrained(str(MODEL_RU_PATH))
        model_ru = model_ru.to(DEVICE)
        model_ru.eval()
        embedder_ru = AutoModel.from_pretrained(str(MODEL_RU_PATH))
        embedder_ru = embedder_ru.to(DEVICE)
        embedder_ru.eval()
        print("   Русская модель загружена")
        model_ru_available = True
    except Exception as e:
        print(f"   Ошибка загрузки русской модели: {e}")

# 2. Международная модель (Food-101)
model_en_available = False
processor_en = None
model_en = None
embedder_en = None

try:
    print("2. Загрузка международной модели (Food-101)...")
    # Пытаемся загрузить из кэша (или из интернета, если есть соединение)
    processor_en = AutoImageProcessor.from_pretrained("nateraw/food")
    model_en = AutoModelForImageClassification.from_pretrained("nateraw/food")
    model_en = model_en.to(DEVICE)
    model_en.eval()
    embedder_en = AutoModel.from_pretrained("nateraw/food")
    embedder_en = embedder_en.to(DEVICE)
    embedder_en.eval()
    print("   Международная модель загружена")
    model_en_available = True
except Exception as e:
    print(f"   Международная модель не загружена: {e}")
    print("   Будет использоваться только русская модель (если доступна)")

print("=" * 50)
print("Готово!")
print("=" * 50)

# ------------------- СЛОВАРИ ПЕРЕВОДОВ -------------------
# Словарь перевода английских названий (для международной модели)
EN_TO_RU = {
    "pizza": "Пицца",
    "cheesecake": "Чизкейк",
    "donuts": "Пончики",
    "birthday_cake": "Торт",
    "chocolate_cake": "Шоколадный торт",
    "carrot_cake": "Морковный торт",
    "ice_cream": "Мороженое",
    "waffles": "Вафли",
    "pancakes": "Блины",
    "french_toast": "Французский тост",
    "muffin": "Маффин",
    "cookie": "Печенье",
    "soup": "Суп",
    "borscht": "Борщ",
    "caesar_salad": "Салат Цезарь",
    "greek_salad": "Греческий салат",
    "caprese_salad": "Капрезе",
    "pasta": "Паста",
    "spaghetti_bolognese": "Спагетти Болоньезе",
    "spaghetti_carbonara": "Спагетти Карбонара",
    "lasagna": "Лазанья",
    "fried_rice": "Жареный рис",
    "risotto": "Ризотто",
    "paella": "Паэлья",
    "pilaf": "Плов",
    "dumplings": "Пельмени",
    "gyozas": "Гёдза",
    "spring_rolls": "Спринг-роллы",
    "sushi": "Суши",
    "sashimi": "Сашими",
    "ramen": "Лапша",
    "burger": "Бургер",
    "hamburger": "Гамбургер",
    "cheeseburger": "Чизбургер",
    "hot_dog": "Хот-дог",
    "sandwich": "Сэндвич",
    "tacos": "Тако",
    "burrito": "Буррито",
    "omelette": "Омлет",
    "steak": "Стейк",
    "fried_chicken": "Жареная курица",
    "french_fries": "Картофель фри",
    "onion_rings": "Луковые кольца",
    "garlic_bread": "Чесночный хлеб",
    "apple": "Яблоко",
    "banana": "Банан",
    "orange": "Апельсин",
    "strawberry": "Клубника",
    "grape": "Виноград",
    "watermelon": "Арбуз",
    "pear": "Груша",
    "peach": "Персик",
    "cherry": "Вишня",
    "pineapple": "Ананас",
    "broccoli": "Брокколи",
    "cauliflower": "Цветная капуста",
    "carrot": "Морковь",
    "potato": "Картофель",
    "tomato": "Помидор",
    "cucumber": "Огурец",
    "lettuce": "Салат листовой",
    "onion": "Лук",
    "bell_pepper": "Перец",
    "corn": "Кукуруза",
    "zucchini": "Кабачок",
    "avocado": "Авокадо",
    "rice": "Рис",
    "bread": "Хлеб",
    "baguette": "Батон",
    "croissant": "Круассан",
    "bagel": "Бублик",
    "pretzel": "Крендель",
    "naan": "Лепешка",
    "coffee": "Кофе",
    "tea": "Чай",
    "juice": "Сок",
    "milkshake": "Молочный коктейль",
    "smoothie": "Смузи",
    "soda": "Газировка",
    "plate": "Тарелка",
    "food": "Еда",
    "salad": "Салат",
    "hot_and_sour_soup": "Кисло-острый суп",
    "clam_chowder": "Суп из моллюсков",
    "miso_soup": "Мисо суп",
    "french_onion_soup": "Луковый суп",
    "beet_salad": "Свекольный салат",
    "seaweed_salad": "Салат из морской капусты",
    "macaroni_and_cheese": "Макароны с сыром",
    "pulled_pork_sandwich": "Сэндвич с тянутым мясом",
    "lobster_roll_sandwich": "Сэндвич с омаром",
    "eggs_benedict": "Яйца Бенедикт",
    "huevos_rancheros": "Яйца по-мексикански",
    "prime_rib": "Ростбиф",
    "baby_back_ribs": "Ребрышки",
    "beef_carpaccio": "Карпаччо",
    "tuna_tartare": "Тартар из тунца",
    "ceviche": "Севиче",
    "crab_cakes": "Крабовые котлеты",
    "deviled_eggs": "Фаршированные яйца",
    "cheese_plate": "Сырная тарелка",
}

# Словарь русских названий для русской модели
CATEGORIES_PATH = Path("categories.json")
if CATEGORIES_PATH.exists():
    with open(CATEGORIES_PATH, 'r', encoding='utf-8') as f:
        ID_TO_RU = json.load(f)
    print(f"Загружено {len(ID_TO_RU)} категорий для русской модели")
else:
    ID_TO_RU = {}
    print("ВНИМАНИЕ: categories.json не найден")

# ------------------- ФУНКЦИИ ДЛЯ РАБОТЫ С МОДЕЛЯМИ -------------------
def get_embedding(image_path, model_type="international"):
    """Получает эмбеддинг от указанной модели"""
    if model_type == "russian" and model_ru_available:
        image = Image.open(image_path).convert('RGB')
        inputs = processor_ru(images=image, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            outputs = embedder_ru(**inputs)
            embeddings = outputs.last_hidden_state.mean(dim=1).squeeze().cpu().numpy()
        return embeddings
    else:
        # По умолчанию используем международную модель, если доступна
        if model_en_available:
            image = Image.open(image_path).convert('RGB')
            inputs = processor_en(images=image, return_tensors="pt").to(DEVICE)
            with torch.no_grad():
                outputs = embedder_en(**inputs)
                embeddings = outputs.last_hidden_state.mean(dim=1).squeeze().cpu().numpy()
            return embeddings
        else:
            # Если международной нет, пытаемся использовать русскую (но это уже не эмбеддер той же модели)
            if model_ru_available:
                image = Image.open(image_path).convert('RGB')
                inputs = processor_ru(images=image, return_tensors="pt").to(DEVICE)
                with torch.no_grad():
                    outputs = embedder_ru(**inputs)
                    embeddings = outputs.last_hidden_state.mean(dim=1).squeeze().cpu().numpy()
                return embeddings
            else:
                raise RuntimeError("Нет доступных моделей для получения эмбеддинга")

def predict_dish(image_path):
    """
    Определяет блюдо: сначала русская модель (если есть и уверена), потом международная.
    Возвращает название (русское), уверенность и название модели.
    """
    # 1. Пробуем русскую модель
    if model_ru_available:
        image = Image.open(image_path).convert('RGB')
        inputs_ru = processor_ru(images=image, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            outputs_ru = model_ru(**inputs_ru)
            probs_ru = torch.nn.functional.softmax(outputs_ru.logits, dim=-1)[0]
        top_prob_ru, top_idx_ru = torch.max(probs_ru, dim=0)
        confidence_ru = top_prob_ru.item() * 100
        class_id_ru = str(top_idx_ru.item())
        if confidence_ru >= 50 and class_id_ru in ID_TO_RU:
            return ID_TO_RU[class_id_ru], confidence_ru, "russian"
    
    # 2. Если русская не выдала уверенный результат, используем международную
    if model_en_available:
        image = Image.open(image_path).convert('RGB')
        inputs_en = processor_en(images=image, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            outputs_en = model_en(**inputs_en)
            probs_en = torch.nn.functional.softmax(outputs_en.logits, dim=-1)[0]
        top_prob_en, top_idx_en = torch.max(probs_en, dim=0)
        confidence_en = top_prob_en.item() * 100
        eng_label = model_en.config.id2label[top_idx_en.item()]
        rus_label = EN_TO_RU.get(eng_label, eng_label.replace("_", " ").title())
        return rus_label, confidence_en, "international"
    
    # Если ни одна модель не доступна
    return "Ошибка: модели не загружены", 0, "none"

def predict_top3(image_path):
    """Возвращает топ-3 предсказания, объединяя обе модели"""
    results = []
    # Получаем предсказания русской модели
    if model_ru_available:
        image = Image.open(image_path).convert('RGB')
        inputs_ru = processor_ru(images=image, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            outputs_ru = model_ru(**inputs_ru)
            probs_ru = torch.nn.functional.softmax(outputs_ru.logits, dim=-1)[0]
        top_probs_ru, top_idxs_ru = torch.topk(probs_ru, 3)
        for prob, idx in zip(top_probs_ru, top_idxs_ru):
            confidence = prob.item() * 100
            class_id = str(idx.item())
            dish_name = ID_TO_RU.get(class_id, f"Блюдо #{class_id}")
            results.append((dish_name, confidence))
    # Получаем предсказания международной модели
    if model_en_available:
        image = Image.open(image_path).convert('RGB')
        inputs_en = processor_en(images=image, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            outputs_en = model_en(**inputs_en)
            probs_en = torch.nn.functional.softmax(outputs_en.logits, dim=-1)[0]
        top_probs_en, top_idxs_en = torch.topk(probs_en, 3)
        for prob, idx in zip(top_probs_en, top_idxs_en):
            confidence = prob.item() * 100
            eng_label = model_en.config.id2label[idx.item()]
            rus_label = EN_TO_RU.get(eng_label, eng_label.replace("_", " ").title())
            results.append((rus_label, confidence))
    # Сортируем по убыванию уверенности и убираем дубликаты названий
    results.sort(key=lambda x: x[1], reverse=True)
    seen = set()
    unique_results = []
    for name, conf in results:
        if name not in seen and len(unique_results) < 3:
            seen.add(name)
            unique_results.append((name, conf))
    return unique_results

# ------------------- БАЗА ДАННЫХ -------------------
def init_database():
    conn = sqlite3.connect('food_diary.db')
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS diary (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT,
            meal_type TEXT,
            dish_name TEXT,
            weight_grams REAL,
            calories INTEGER
        )
    ''')
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS foods (
            name TEXT PRIMARY KEY,
            calories_per_100g INTEGER
        )
    ''')
    conn.commit()
    return conn, cursor

# ------------------- КЭШ -------------------
CACHE_FILE = Path("recognition_cache.json")
def load_cache():
    if CACHE_FILE.exists():
        with open(CACHE_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {}

def save_cache(cache):
    with open(CACHE_FILE, 'w', encoding='utf-8') as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)

# ------------------- ГЛАВНОЕ ОКНО -------------------
class MainWindow(qtw.QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Дневник питания")
        self.setGeometry(100, 100, 1200, 800)
        self.conn, self.cursor = init_database()
        self.current_image_path = None
        self.cache = load_cache()
        self.current_date = datetime.now().date()
        self.add_date = datetime.now().date()
        self.current_top3 = []
        
        self.embedding_memory = EmbeddingMemory(dimension=768)
        
        self.setup_ui()
        self.setup_signals()
        self.refresh_diary()
    
    def setup_ui(self):
        left_widget = qtw.QWidget()
        left_layout = qtw.QVBoxLayout(left_widget)
        left_layout.setSpacing(15)
        
        self.load_btn = qtw.QPushButton("📸 Загрузить фото блюда")
        self.load_btn.setFixedHeight(40)
        self.image_path_label = qtw.QLabel("Файл не выбран")
        self.image_path_label.setWordWrap(True)
        
        result_layout = qtw.QHBoxLayout()
        self.recognition_result_label = qtw.QLabel("Блюдо не распознано")
        self.recognition_result_label.setStyleSheet("font-weight: bold; font-size: 14px;")
        self.correct_btn = qtw.QPushButton("✏️ Исправить")
        self.correct_btn.setFixedHeight(30)
        self.correct_btn.setVisible(False)
        result_layout.addWidget(self.recognition_result_label)
        result_layout.addWidget(self.correct_btn)
        result_layout.addStretch()
        
        weight_layout = qtw.QHBoxLayout()
        weight_layout.addWidget(qtw.QLabel("Вес блюда (грамм):"))
        self.weight_input = qtw.QLineEdit()
        self.weight_input.setPlaceholderText("например, 200")
        weight_layout.addWidget(self.weight_input)
        weight_layout.addWidget(qtw.QLabel("грамм"))
        weight_layout.addStretch()
        
        meal_layout = qtw.QHBoxLayout()
        meal_layout.addWidget(qtw.QLabel("Приём пищи:"))
        self.meal_combo = qtw.QComboBox()
        self.meal_combo.addItems(["Завтрак", "Обед", "Ужин", "Перекус"])
        meal_layout.addWidget(self.meal_combo)
        meal_layout.addStretch()
        
        add_date_layout = qtw.QHBoxLayout()
        add_date_layout.addWidget(qtw.QLabel("📅 Добавить за число:"))
        self.add_date_edit = qtw.QDateEdit()
        self.add_date_edit.setCalendarPopup(True)
        self.add_date_edit.setDate(qtc.QDate.currentDate())
        self.add_date_edit.setDisplayFormat("dd.MM.yyyy")
        add_date_layout.addWidget(self.add_date_edit)
        add_date_layout.addStretch()
        
        self.add_btn = qtw.QPushButton("➕ Добавить в дневник")
        self.add_btn.setFixedHeight(40)
        self.stats_btn = qtw.QPushButton("📈 Показать статистику")
        self.stats_btn.setFixedHeight(40)
        
        self.notification_label = qtw.QLabel("")
        self.notification_label.setVisible(False)
        
        left_layout.addWidget(self.load_btn)
        left_layout.addWidget(self.image_path_label)
        left_layout.addLayout(result_layout)
        left_layout.addLayout(weight_layout)
        left_layout.addLayout(meal_layout)
        left_layout.addLayout(add_date_layout)
        left_layout.addWidget(self.add_btn)
        left_layout.addWidget(self.stats_btn)
        left_layout.addWidget(self.notification_label)
        left_layout.addStretch()
        
        right_widget = qtw.QWidget()
        right_layout = qtw.QVBoxLayout(right_widget)
        
        date_layout = qtw.QHBoxLayout()
        self.today_btn = qtw.QPushButton("📅 Сегодня")
        self.yesterday_btn = qtw.QPushButton("⬅️ Вчера")
        self.date_edit = qtw.QDateEdit()
        self.date_edit.setCalendarPopup(True)
        self.date_edit.setDate(qtc.QDate.currentDate())
        self.date_edit.setDisplayFormat("dd.MM.yyyy")
        date_layout.addWidget(self.today_btn)
        date_layout.addWidget(self.yesterday_btn)
        date_layout.addWidget(self.date_edit)
        date_layout.addStretch()
        right_layout.addLayout(date_layout)
        
        self.table = qtw.QTableWidget()
        self.table.setColumnCount(6)
        self.table.setHorizontalHeaderLabels(["Приём пищи", "Блюдо", "Вес (г)", "Калории", "✏️", "🗑"])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setEditTriggers(qtw.QTableWidget.NoEditTriggers)
        right_layout.addWidget(self.table)
        
        self.total_label = qtw.QLabel("Общая сумма калорий за день: 0 ккал")
        self.total_label.setStyleSheet("font-weight: bold; font-size: 14px;")
        right_layout.addWidget(self.total_label)
        
        main_layout = qtw.QHBoxLayout()
        main_layout.addWidget(left_widget, 1)
        main_layout.addWidget(right_widget, 2)
        self.setLayout(main_layout)
    
    def setup_signals(self):
        self.load_btn.clicked.connect(self.load_image)
        self.add_btn.clicked.connect(self.add_to_diary)
        self.stats_btn.clicked.connect(self.show_stats)
        self.today_btn.clicked.connect(self.set_today)
        self.yesterday_btn.clicked.connect(self.set_yesterday)
        self.date_edit.dateChanged.connect(self.on_date_changed)
        self.correct_btn.clicked.connect(self.correct_recognition)
    
    def show_notification(self, text, is_error=False):
        color = "#f44336" if is_error else "#4CAF50"
        self.notification_label.setStyleSheet(f"color: {color}; font-weight: bold;")
        self.notification_label.setText(text)
        self.notification_label.setVisible(True)
        qtc.QTimer.singleShot(3000, lambda: self.notification_label.setVisible(False))
    
    def refresh_diary(self):
        date_str = self.current_date.strftime("%Y-%m-%d")
        self.cursor.execute('''
            SELECT id, meal_type, dish_name, weight_grams, calories
            FROM diary WHERE date = ?
            ORDER BY 
                CASE meal_type
                    WHEN 'Завтрак' THEN 1
                    WHEN 'Обед' THEN 2
                    WHEN 'Ужин' THEN 3
                    WHEN 'Перекус' THEN 4
                END
        ''', (date_str,))
        rows = self.cursor.fetchall()
        self.table.setRowCount(len(rows))
        total = 0
        for i, (rid, meal, dish, weight, cal) in enumerate(rows):
            total += cal
            self.table.setItem(i, 0, qtw.QTableWidgetItem(meal))
            self.table.setItem(i, 1, qtw.QTableWidgetItem(dish))
            self.table.setItem(i, 2, qtw.QTableWidgetItem(str(weight)))
            self.table.setItem(i, 3, qtw.QTableWidgetItem(str(cal)))
            
            edit_btn = qtw.QPushButton("✏️")
            edit_btn.setFixedSize(30, 25)
            edit_btn.clicked.connect(lambda checked, id=rid, m=meal, d=dish, w=weight, c=cal: self.edit_entry(id, m, d, w, c))
            self.table.setCellWidget(i, 4, edit_btn)
            
            del_btn = qtw.QPushButton("🗑")
            del_btn.setFixedSize(30, 25)
            del_btn.clicked.connect(lambda checked, id=rid: self.delete_entry(id))
            self.table.setCellWidget(i, 5, del_btn)
        
        self.total_label.setText(f"Общая сумма калорий за {date_str}: {total} ккал")
    
    def edit_entry(self, entry_id, old_meal, old_dish, old_weight, old_cal):
        dialog = qtw.QDialog(self)
        dialog.setWindowTitle("Редактирование записи")
        dialog.setModal(True)
        layout = qtw.QVBoxLayout()
        
        layout.addWidget(qtw.QLabel("Блюдо:"))
        dish_edit = qtw.QLineEdit(old_dish)
        layout.addWidget(dish_edit)
        
        layout.addWidget(qtw.QLabel("Вес (грамм):"))
        weight_edit = qtw.QLineEdit(str(int(old_weight)))
        layout.addWidget(weight_edit)
        
        layout.addWidget(qtw.QLabel("Приём пищи:"))
        meal_combo = qtw.QComboBox()
        meal_combo.addItems(["Завтрак", "Обед", "Ужин", "Перекус"])
        meal_combo.setCurrentText(old_meal)
        layout.addWidget(meal_combo)
        
        buttons = qtw.QDialogButtonBox(qtw.QDialogButtonBox.Ok | qtw.QDialogButtonBox.Cancel)
        
        def save_changes():
            new_dish = dish_edit.text().strip()
            if not new_dish:
                self.show_notification("Введите название блюда", is_error=True)
                return
            try:
                new_weight = float(weight_edit.text().strip())
                if new_weight <= 0:
                    raise ValueError
            except:
                self.show_notification("Введите корректный вес", is_error=True)
                return
            
            new_meal = meal_combo.currentText()
            
            self.cursor.execute("SELECT calories_per_100g FROM foods WHERE name = ?", (new_dish,))
            row = self.cursor.fetchone()
            if row:
                kcal_per_100 = row[0]
            else:
                kcal_per_100, ok = qtw.QInputDialog.getInt(self, "Калорийность", 
                                                           f"Введите калорийность для '{new_dish}' (ккал/100г):", 100, 0, 1000)
                if not ok:
                    return
                self.cursor.execute("INSERT OR REPLACE INTO foods (name, calories_per_100g) VALUES (?, ?)", 
                                   (new_dish, kcal_per_100))
                self.conn.commit()
            
            new_cal = int((kcal_per_100 * new_weight) / 100)
            
            self.cursor.execute('''
                UPDATE diary SET meal_type=?, dish_name=?, weight_grams=?, calories=?
                WHERE id=?
            ''', (new_meal, new_dish, new_weight, new_cal, entry_id))
            self.conn.commit()
            
            self.show_notification("Запись обновлена")
            self.refresh_diary()
            dialog.accept()
        
        buttons.accepted.connect(save_changes)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        
        dialog.setLayout(layout)
        dialog.exec_()
    
    def delete_entry(self, entry_id):
        reply = qtw.QMessageBox.question(self, "Удаление", "Удалить эту запись?",
                                         qtw.QMessageBox.Yes | qtw.QMessageBox.No)
        if reply == qtw.QMessageBox.Yes:
            self.cursor.execute("DELETE FROM diary WHERE id = ?", (entry_id,))
            self.conn.commit()
            self.refresh_diary()
            self.show_notification("Запись удалена")
    
    def set_today(self):
        self.current_date = datetime.now().date()
        self.date_edit.setDate(qtc.QDate.currentDate())
        self.refresh_diary()
    
    def set_yesterday(self):
        self.current_date = datetime.now().date() - timedelta(days=1)
        self.date_edit.setDate(qtc.QDate.currentDate().addDays(-1))
        self.refresh_diary()
    
    def on_date_changed(self, qdate):
        self.current_date = qdate.toPyDate()
        self.refresh_diary()
    
    def load_image(self):
        file_path, _ = qtw.QFileDialog.getOpenFileName(
            self, "Выберите фотографию блюда", "",
            "Images (*.png *.jpg *.jpeg *.bmp)"
        )
        if not file_path:
            return
        self.current_image_path = file_path
        self.image_path_label.setText(file_path)
        
        file_hash = hashlib.md5(open(file_path, 'rb').read()).hexdigest()
        if file_hash in self.cache:
            cached_name = self.cache[file_hash]
            self.recognition_result_label.setText(cached_name)
            self.correct_btn.setVisible(True)
            self.show_notification(f"Использовано сохранённое блюдо: {cached_name}")
            return
        
        # Поиск в памяти эмбеддингов (используем любую доступную модель)
        self.recognition_result_label.setText("Поиск в памяти...")
        self.correct_btn.setVisible(False)
        self.show_notification("Ищем знакомое блюдо...")
        try:
            # Пытаемся получить эмбеддинг от международной модели, если она доступна
            if model_en_available:
                emb = get_embedding(file_path, "international")
            elif model_ru_available:
                emb = get_embedding(file_path, "russian")
            else:
                raise RuntimeError("Нет доступных моделей")
            dish_name, calories = self.embedding_memory.search(emb, threshold=0.6)
            if dish_name is not None:
                self.recognition_result_label.setText(dish_name)
                self.correct_btn.setVisible(True)
                self.show_notification(f"Узнано блюдо: {dish_name} (из памяти)")
                self.cache[file_hash] = dish_name
                save_cache(self.cache)
                return
        except Exception as e:
            print("Ошибка поиска в памяти:", e)
        
        self.recognition_result_label.setText("Распознавание...")
        self.show_notification("Анализируем фото...")
        self.worker = PredictWorker(file_path)
        self.worker.finished_signal.connect(self.on_prediction_finished)
        self.worker.start()
    
    def on_prediction_finished(self, top3_list):
        self.current_top3 = top3_list
        if not top3_list:
            self.recognition_result_label.setText("Ошибка распознавания")
            self.correct_btn.setVisible(False)
            return
        best_name, best_conf = top3_list[0]
        self.recognition_result_label.setText(f"{best_name} (уверенность: {best_conf:.1f}%)")
        self.correct_btn.setVisible(True)
    
    def correct_recognition(self):
        dialog = qtw.QDialog(self)
        dialog.setWindowTitle("Исправление блюда")
        dialog.setModal(True)
        layout = qtw.QVBoxLayout()
        layout.addWidget(qtw.QLabel("Выберите правильный вариант или введите свой:"))
        
        for name, conf in self.current_top3:
            btn = qtw.QPushButton(f"{name} ({conf:.1f}%)")
            btn.clicked.connect(lambda checked, n=name: self.apply_correction(dialog, n))
            layout.addWidget(btn)
        
        layout.addWidget(qtw.QLabel("--- или введите новое блюдо ---"))
        name_edit = qtw.QLineEdit()
        name_edit.setPlaceholderText("Название блюда")
        layout.addWidget(name_edit)
        
        kcal_edit = qtw.QLineEdit()
        kcal_edit.setPlaceholderText("Калорийность на 100 г")
        layout.addWidget(kcal_edit)
        
        buttons = qtw.QDialogButtonBox(qtw.QDialogButtonBox.Ok | qtw.QDialogButtonBox.Cancel)
        buttons.accepted.connect(lambda: self.apply_new_entry(dialog, name_edit.text(), kcal_edit.text()))
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        
        dialog.setLayout(layout)
        dialog.exec_()
    
    def apply_correction(self, dialog, dish_name):
        dialog.accept()
        self.recognition_result_label.setText(dish_name)
        if self.current_image_path:
            file_hash = hashlib.md5(open(self.current_image_path, 'rb').read()).hexdigest()
            self.cache[file_hash] = dish_name
            save_cache(self.cache)
        
        reply = qtw.QMessageBox.question(self, "Запомнить это блюдо?",
                                         f"Добавить это фото '{dish_name}' в память для будущего распознавания?",
                                         qtw.QMessageBox.Yes | qtw.QMessageBox.No)
        if reply == qtw.QMessageBox.Yes:
            self.cursor.execute("SELECT calories_per_100g FROM foods WHERE name = ?", (dish_name,))
            row = self.cursor.fetchone()
            if row:
                kcal = row[0]
            else:
                kcal, ok = qtw.QInputDialog.getInt(self, "Калорийность", f"Введите калорийность для '{dish_name}' (ккал/100г):", 100, 0, 1000)
                if not ok:
                    return
                self.cursor.execute("INSERT OR REPLACE INTO foods (name, calories_per_100g) VALUES (?, ?)", (dish_name, kcal))
                self.conn.commit()
            try:
                # Используем доступную модель для получения эмбеддинга
                if model_en_available:
                    emb = get_embedding(self.current_image_path, "international")
                elif model_ru_available:
                    emb = get_embedding(self.current_image_path, "russian")
                else:
                    raise RuntimeError("Нет доступных моделей")
                self.embedding_memory.add(emb, dish_name, kcal)
                self.show_notification(f"Фото добавлено в память для '{dish_name}'")
            except Exception as e:
                self.show_notification(f"Ошибка: {e}", is_error=True)
        else:
            self.show_notification(f"Блюдо исправлено на: {dish_name}")
    
    def apply_new_entry(self, dialog, new_name, kcal_text):
        if not new_name.strip():
            self.show_notification("Введите название блюда", is_error=True)
            return
        new_name = new_name.strip()
        if kcal_text.strip():
            try:
                kcal = int(kcal_text.strip())
            except:
                self.show_notification("Калорийность должна быть числом", is_error=True)
                return
        else:
            self.cursor.execute("SELECT calories_per_100g FROM foods WHERE name = ?", (new_name,))
            row = self.cursor.fetchone()
            if row:
                kcal = row[0]
            else:
                kcal, ok = qtw.QInputDialog.getInt(self, "Калорийность", f"Введите калорийность для '{new_name}' (ккал/100г):", 100, 0, 1000)
                if not ok:
                    return
        
        self.cursor.execute("INSERT OR REPLACE INTO foods (name, calories_per_100g) VALUES (?, ?)", (new_name, kcal))
        self.conn.commit()
        
        reply = qtw.QMessageBox.question(self, "Запомнить блюдо",
                                         f"Добавить '{new_name}' в память?\nВыберите 2-3 фото с разных ракурсов.",
                                         qtw.QMessageBox.Yes | qtw.QMessageBox.No)
        if reply == qtw.QMessageBox.Yes:
            self.add_dish_to_memory(new_name, kcal)
        
        self.recognition_result_label.setText(new_name)
        if self.current_image_path:
            file_hash = hashlib.md5(open(self.current_image_path, 'rb').read()).hexdigest()
            self.cache[file_hash] = new_name
            save_cache(self.cache)
        self.show_notification(f"Блюдо '{new_name}' добавлено ({kcal} ккал/100г)")
        dialog.accept()
    
    def add_dish_to_memory(self, dish_name, calories_per_100g):
        num_photos, ok = qtw.QInputDialog.getInt(self, "Количество фото",
                                                 f"Сколько фото '{dish_name}' добавить? (2-3 достаточно)",
                                                 2, 1, 10)
        if not ok:
            return
        added = 0
        for i in range(num_photos):
            file_path, _ = qtw.QFileDialog.getOpenFileName(
                self, f"Фото {i+1} для '{dish_name}'", "",
                "Images (*.png *.jpg *.jpeg *.bmp)"
            )
            if not file_path:
                continue
            try:
                if model_en_available:
                    emb = get_embedding(file_path, "international")
                elif model_ru_available:
                    emb = get_embedding(file_path, "russian")
                else:
                    raise RuntimeError("Нет доступных моделей")
                self.embedding_memory.add(emb, dish_name, calories_per_100g)
                added += 1
                self.show_notification(f"Фото {i+1} добавлено")
            except Exception as e:
                self.show_notification(f"Ошибка: {e}", is_error=True)
        if added > 0:
            self.show_notification(f"'{dish_name}' запомнен с {added} фото!")
        else:
            self.show_notification("Не добавлено ни одного фото", is_error=True)
    
    def add_to_diary(self):
        dish_name = self.recognition_result_label.text()
        if " (уверенность" in dish_name:
            dish_name = dish_name.split(" (уверенность")[0]
        weight_text = self.weight_input.text().strip()
        meal = self.meal_combo.currentText()
        
        selected_date = self.add_date_edit.date().toPyDate()
        
        if dish_name in ("Блюдо не распознано", "Распознавание...", "Ошибка распознавания", "Поиск в памяти...") or not weight_text:
            self.show_notification("Загрузите фото, дождитесь распознавания, укажите вес", is_error=True)
            return
        try:
            weight = float(weight_text)
            if weight <= 0:
                raise ValueError
        except:
            self.show_notification("Введите корректный вес", is_error=True)
            return
        
        self.cursor.execute("SELECT calories_per_100g FROM foods WHERE name = ?", (dish_name,))
        row = self.cursor.fetchone()
        if row:
            kcal_per_100 = row[0]
        else:
            kcal_per_100, ok = qtw.QInputDialog.getInt(self, "Калорийность", f"Калорийность '{dish_name}' (ккал/100г):", 100, 0, 1000)
            if not ok:
                return
            self.cursor.execute("INSERT OR REPLACE INTO foods (name, calories_per_100g) VALUES (?, ?)", (dish_name, kcal_per_100))
            self.conn.commit()
        
        total_cal = int((kcal_per_100 * weight) / 100)
        date_str = selected_date.strftime("%Y-%m-%d")
        
        self.cursor.execute('''
            INSERT INTO diary (date, meal_type, dish_name, weight_grams, calories)
            VALUES (?, ?, ?, ?, ?)
        ''', (date_str, meal, dish_name, weight, total_cal))
        self.conn.commit()
        
        self.show_notification(f"✅ Добавлено: {dish_name} ({weight} г) – {total_cal} ккал за {date_str}")
        self.weight_input.clear()
        
        if self.current_date == selected_date:
            self.refresh_diary()
    
    def show_stats(self):
        self.cursor.execute('''
            SELECT date, SUM(calories) FROM diary 
            WHERE date >= date('now', '-7 days')
            GROUP BY date ORDER BY date
        ''')
        data = self.cursor.fetchall()
        if not data:
            self.show_notification("Нет данных за неделю", is_error=True)
            return
        dates = [row[0] for row in data]
        calories = [row[1] for row in data]
        plt.rcParams['toolbar'] = 'None'
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(dates, calories, marker='o', color='#4CAF50', linewidth=2)
        ax.set_title('Динамика калорий за неделю', fontsize=14)
        ax.set_xlabel('Дата', fontsize=12)
        ax.set_ylabel('Калории (ккал)', fontsize=12)
        ax.grid(True, linestyle='--', alpha=0.6)
        ax.tick_params(axis='x', rotation=45)
        fig.tight_layout()
        plt.show()

class PredictWorker(qtc.QThread):
    finished_signal = qtc.pyqtSignal(list)
    def __init__(self, image_path):
        super().__init__()
        self.image_path = image_path
    def run(self):
        try:
            top3 = predict_top3(self.image_path)
            self.finished_signal.emit(top3)
        except Exception as e:
            print("Ошибка распознавания:", e)
            self.finished_signal.emit([])

if __name__ == "__main__":
    app = qtw.QApplication(sys.argv)
    app.setStyle('Fusion')
    
    # Принудительно устанавливаем светлую палитру для всего приложения
    palette = qtg.QPalette()
    palette.setColor(qtg.QPalette.Window, qtg.QColor(240, 240, 240))      # фон окна светло-серый
    palette.setColor(qtg.QPalette.WindowText, qtg.QColor(0, 0, 0))        # текст окон чёрный
    palette.setColor(qtg.QPalette.Base, qtg.QColor(255, 255, 255))        # фон полей ввода белый
    palette.setColor(qtg.QPalette.AlternateBase, qtg.QColor(245, 245, 245))
    palette.setColor(qtg.QPalette.Text, qtg.QColor(0, 0, 0))              # текст полей ввода чёрный
    palette.setColor(qtg.QPalette.Button, qtg.QColor(53, 53, 53))         # кнопки тёмно-серые
    palette.setColor(qtg.QPalette.ButtonText, qtg.QColor(255, 255, 255))  # текст на кнопках белый
    palette.setColor(qtg.QPalette.BrightText, qtg.QColor(255, 0, 0))
    palette.setColor(qtg.QPalette.Highlight, qtg.QColor(42, 130, 218))
    palette.setColor(qtg.QPalette.HighlightedText, qtg.QColor(255, 255, 255))
    app.setPalette(palette)
    
    # Таблица и заголовки – отдельно через стили
    app.setStyleSheet("""
        QTableWidget {
            background-color: #ffffff;
            alternate-background-color: #f9f9f9;
            gridline-color: #d0d0d0;
            color: #000000;
        }
        QTableWidget::item {
            color: #000000;
        }
        QHeaderView::section {
            background-color: #e0e0e0;
            color: #000000;
            padding: 4px;
        }
        QLineEdit, QComboBox, QDateEdit {
            background-color: #ffffff;
            color: #000000;
            border: 1px solid #aaa;
            border-radius: 4px;
            padding: 4px;
        }
        QLabel {
            color: #000000;
        }
        QPushButton {
            background-color: #2c3e66;
            color: white;
            border: none;
            border-radius: 6px;
            padding: 6px 12px;
        }
        QPushButton:hover {
            background-color: #1e2b47;
        }
    """)
    
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())