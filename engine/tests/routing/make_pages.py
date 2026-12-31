"""make_pages.py FONT_DIR : draws the pages of the routing test (tests/routing/*.png) and writes the true lines with the reader that has to read them
(cases.json). The pages are kept in the repository; run this only to change them. Fonts: Noto (OFL)."""
import json, os, sys
from PIL import Image, ImageDraw, ImageFont
F = sys.argv[1]; HERE = os.path.dirname(os.path.abspath(__file__))
def font(name, size):
    for d, _, fs in os.walk(F):
        for f in fs:
            if f.startswith(name): return ImageFont.truetype(os.path.join(d, f), size)
    raise SystemExit(f'font {name} not found')
LATIN, CYR, GRK, AR, AREXT, CKB, KANA, HAN, HANGUL, THAI, HEB, VIE = 'ocr-latin|latd_rec|v6_tiny_rec', 'cyrd_rec', 'ocr-greek', 'ocr-arabic', 'arx113_rec', 'ckb28_rec', 'v6_small_rec_fg', 'v6_tiny_rec', 'ocr-korean', 'ocr-thai', 'hebrew', ''   # Vietnamese: replaced by the page language rule, which keeps the first reader's name
S, A, C, T, H = 'NotoSans-Regular', 'NotoNaskhArabic', 'NotoSansCJK', 'NotoSansThai', 'NotoSansHebrew'
P = {   # page: (width, height, [(font, reader, text)])
 'english': (720, 1560, [(S, LATIN, t) for t in ('Settings and privacy', 'Your storage is almost full', 'Turn on notifications', 'Last backup: yesterday', 'Send feedback to support')]),
 'russian': (720, 1560, [(S, CYR, t) for t in ('Настройки и безопасность', 'Память почти заполнена', 'Включить уведомления', 'Отправить сообщение', 'Последнее обновление')]),
 'greek': (720, 1560, [(S, GRK, t) for t in ('Ρυθμίσεις και ασφάλεια', 'Ο αποθηκευτικός χώρος', 'Ενεργοποίηση ειδοποιήσεων', 'Αποστολή μηνύματος', 'Τελευταία ενημέρωση')]),
 'arabic': (720, 1560, [(A, AR, t) for t in ('الإعدادات والخصوصية', 'مساحة التخزين ممتلئة', 'تشغيل الإشعارات', 'إرسال رسالة جديدة', 'آخر نسخة احتياطية')]),
 'persian': (720, 1560, [(A, AREXT, t) for t in ('تنظیمات و حریم خصوصی', 'گزارش مشکل به پشتیبانی', 'پشتیبان گیری از گوشی', 'چگونه می توانم کمک کنم', 'پیام های خوانده نشده')]),
 'sorani': (720, 1560, [(A, CKB, t) for t in ('ڕێکخستنەکان و پاراستن', 'هەواڵەکانی ئەمڕۆی کوردستان', 'ناردنی نامەیەکی نوێ', 'دوایین نوێکردنەوە', 'چۆن دەتوانم یارمەتی بدەم')]),
 'japanese': (720, 1560, [(C, KANA, t) for t in ('設定とプライバシー', 'ストレージの空き容量', '通知をオンにする', '新しいメッセージを送る', '最後のバックアップは昨日です')]),
 'chinese': (720, 1560, [(C, HAN, t) for t in ('设置与隐私', '存储空间即将用完', '打开通知权限', '发送新的消息', '最近一次备份是昨天')]),
 'korean': (720, 1560, [(C, HANGUL, t) for t in ('설정 및 개인정보 보호', '저장 공간이 부족합니다', '알림을 켜세요', '새 메시지 보내기', '마지막 백업은 어제입니다')]),
 'thai': (720, 1560, [(T, THAI, t) for t in ('การตั้งค่าและความเป็นส่วนตัว', 'พื้นที่จัดเก็บใกล้เต็มแล้ว', 'เปิดการแจ้งเตือน', 'ส่งข้อความใหม่', 'สำรองข้อมูลล่าสุดเมื่อวานนี้')]),
 'hebrew': (720, 1560, [(H, HEB, t) for t in ('הגדרות ופרטיות', 'שטח האחסון כמעט מלא', 'הפעלת התראות', 'שליחת הודעה חדשה', 'הגיבוי האחרון היה אתמול')]),
 'vietnamese': (720, 1560, [(S, VIE, t) for t in ('Cài đặt và quyền riêng tư', 'Bộ nhớ sắp đầy rồi', 'Bật thông báo ứng dụng', 'Gửi tin nhắn mới cho bạn bè', 'Bản sao lưu gần nhất là hôm qua')]),
 'mixed': (720, 1560, [(S, LATIN, 'Choose your language'), (S, CYR, 'Выберите язык интерфейса'), (C, KANA, '表示言語をえらんでください'), (C, HANGUL, '언어를 선택하세요'), (A, AR, 'اختر لغتك المفضلة'), (S, LATIN, 'Continue in English')]),
}
cases = {}
for name, (w, h, lines) in P.items():
    im = Image.new('RGB', (w, h), (250, 250, 250)); d = ImageDraw.Draw(im); d.rectangle((0, 0, w, 110), fill=(40, 60, 120)); d.text((40, 30), '12:45', font=font(S, 36), fill=(255, 255, 255)); y = 200
    for f, r, t in lines:
        ft = font(f, 38); rtl = f in (A, H); d.text((w - 50 if rtl else 50, y), t, font=ft, fill=(30, 30, 30), anchor='ra' if rtl else 'la', direction='rtl' if rtl else None); y += 210; d.line((0, y - 60, w, y - 60), fill=(220, 220, 220), width=2)
    im.save(f'{HERE}/{name}.png', optimize=True); cases[name] = [[r, t] for _, r, t in lines]
json.dump(cases, open(f'{HERE}/cases.json', 'w'), ensure_ascii=False, indent=1)
