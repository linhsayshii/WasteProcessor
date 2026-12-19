"""Single source of truth for WasteProcessor taxonomy and Vietnamese disposal guidance."""

from __future__ import annotations

import re
from typing import Any

CANONICAL_CLASSES: list[str] = [
    "E-waste",
    "automobile wastes",
    "battery waste",
    "cardboard waste",
    "general trash",
    "glass waste",
    "light bulbs",
    "metal waste",
    "organic waste",
    "paper waste",
    "plastic waste",
    "textile waste",
]

# Maps normalized raw folder/label names from supported datasets to canonical classes.
RAW_LABEL_MAP: dict[str, str] = {
    # E-waste
    "e waste": "E-waste",
    "ewaste": "E-waste",
    "electronic waste": "E-waste",
    "electronics": "E-waste",
    "keyboard": "E-waste",
    "microwave": "E-waste",
    "mobile": "E-waste",
    "mouse": "E-waste",
    "pcb": "E-waste",
    "player": "E-waste",
    "printer": "E-waste",
    "television": "E-waste",
    "washing machine": "E-waste",
    # Automobile wastes
    "automobile wastes": "automobile wastes",
    "automobile waste": "automobile wastes",
    "auto waste": "automobile wastes",
    "auto wastes": "automobile wastes",
    # Battery waste
    "battery waste": "battery waste",
    "battery": "battery waste",
    "batteries": "battery waste",
    # Cardboard waste
    "cardboard": "cardboard waste",
    "cardboard waste": "cardboard waste",
    "cardboard boxes": "cardboard waste",
    "cardboard packaging": "cardboard waste",
    # General trash
    "trash": "general trash",
    "general trash": "general trash",
    "miscellaneous trash": "general trash",
    "other": "general trash",
    "misc trash": "general trash",
    "styrofoam cups": "general trash",
    "styrofoam food containers": "general trash",
    # Glass waste
    "glass waste": "glass waste",
    "glass": "glass waste",
    "brown glass": "glass waste",
    "green glass": "glass waste",
    "white glass": "glass waste",
    "glass beverage bottles": "glass waste",
    "glass cosmetic containers": "glass waste",
    "glass food jars": "glass waste",
    # Light bulbs
    "light bulbs": "light bulbs",
    "light bulb": "light bulbs",
    "bulbs": "light bulbs",
    "bulb": "light bulbs",
    # Metal waste
    "metal waste": "metal waste",
    "metal": "metal waste",
    "aerosol cans": "metal waste",
    "aluminum food cans": "metal waste",
    "aluminum soda cans": "metal waste",
    "steel food cans": "metal waste",
    # Organic waste
    "organic waste": "organic waste",
    "organic": "organic waste",
    "biological": "organic waste",
    "food organics": "organic waste",
    "vegetation": "organic waste",
    "food waste": "organic waste",
    "coffee grounds": "organic waste",
    "eggshells": "organic waste",
    "tea bags": "organic waste",
    # Paper waste
    "paper waste": "paper waste",
    "paper": "paper waste",
    "magazines": "paper waste",
    "newspaper": "paper waste",
    "office paper": "paper waste",
    "paper cups": "paper waste",
    # Plastic waste
    "plastic waste": "plastic waste",
    "plastic": "plastic waste",
    "disposable plastic cutlery": "plastic waste",
    "plastic cup lids": "plastic waste",
    "plastic detergent bottles": "plastic waste",
    "plastic food containers": "plastic waste",
    "plastic shopping bags": "plastic waste",
    "plastic soda bottles": "plastic waste",
    "plastic straws": "plastic waste",
    "plastic trash bags": "plastic waste",
    "plastic water bottles": "plastic waste",
    # Textile waste
    "textile waste": "textile waste",
    "textile trash": "textile waste",
    "textile": "textile waste",
    "clothes": "textile waste",
    "shoes": "textile waste",
    "clothing": "textile waste",
}


def _clean_label_key(raw_name: str) -> str:
    cleaned = raw_name.strip().lower().replace("_", " ").replace("-", " ")
    return re.sub(r"\s+", " ", cleaned)


def normalize_raw_label(raw_name: str) -> str | None:
    """Normalize a raw dataset class/folder name to a canonical class name, or None if unknown."""
    if not raw_name:
        return None
    key = _clean_label_key(raw_name)
    if key in RAW_LABEL_MAP:
        return RAW_LABEL_MAP[key]
    for canonical in CANONICAL_CLASSES:
        if _clean_label_key(canonical) == key:
            return canonical
    return None


WASTE_KNOWLEDGE_BASE: dict[str, dict[str, Any]] = {
    "E-waste": {
        "vn_name": "Rác thải Điện tử",
        "type": "Rác Điện Tử",
        "group_key": "ewaste",
        "icon": "💻",
        "icon_key": "cpu",
        "badge_color": "#b45309",
        "bin_color": "Điểm thu gom rác điện tử (Chuyên dụng)",
        "disposal": "Không bỏ chung vào thùng rác sinh hoạt. Xóa dữ liệu cá nhân (nếu có) và mang đến điểm thu gom rác thải điện tử, cửa hàng điện máy hoặc chương trình thu hồi chính hãng.",
        "eco_tip": "Tái chế rác điện tử giúp thu hồi kim loại quý (đồng, vàng, bạc) và ngăn chì, thủy ngân thấm vào đất và nguồn nước.",
    },
    "automobile wastes": {
        "vn_name": "Phụ tùng Ô tô / Xe máy",
        "type": "Rác Công Nghiệp",
        "group_key": "industrial",
        "icon": "🔧",
        "icon_key": "wrench",
        "badge_color": "#475569",
        "bin_color": "Điểm thu gom chuyên dụng / Gara (Màu Xám đậm)",
        "disposal": "Phân tách phần kim loại, cao su và các bộ phận dính dầu nhớt. Chuyển giao cho gara, cơ sở sửa chữa hoặc đơn vị thu gom chất thải công nghiệp được cấp phép.",
        "eco_tip": "Một lốp xe hoặc phụ tùng cao su có thể mất hàng trăm năm để phân hủy tự nhiên; tái chế giúp giảm mạnh ô nhiễm đất.",
    },
    "battery waste": {
        "vn_name": "Pin / Ắc quy cũ",
        "type": "Rác Nguy Hại",
        "group_key": "hazardous",
        "icon": "🔋",
        "icon_key": "battery-warning",
        "badge_color": "#b91c1c",
        "bin_color": "Thùng rác nguy hại (Màu Đỏ / Điểm thu gom pin)",
        "disposal": "Dán băng keo kín hai cực của pin lithium để tránh chập cháy, sau đó bỏ vào hộp thu gom pin cũ tại siêu thị, trường học hoặc trung tâm môi trường. Tuyệt đối không đốt hoặc chôn lấp.",
        "eco_tip": "Một viên pin nhỏ bị vứt ra môi trường có thể làm ô nhiễm hàng nghìn lít nước ngầm do chứa kim loại nặng độc hại.",
    },
    "cardboard waste": {
        "vn_name": "Bìa Carton",
        "type": "Rác Tái Chế",
        "group_key": "recyclable",
        "icon": "📦",
        "icon_key": "package",
        "badge_color": "#1d4ed8",
        "bin_color": "Thùng rác tái chế (Màu Xanh dương)",
        "disposal": "Gỡ bỏ băng keo nhựa, ghim kim loại và các vật liệu đệm xốp. Gấp phẳng thùng carton, giữ khô ráo sạch sẽ trước khi bỏ vào thùng tái chế hoặc bán ve chai.",
        "eco_tip": "Tái chế 1 tấn bìa carton tiết kiệm khoảng 17 cây xanh và giảm gần 75% năng lượng so với sản xuất giấy mới.",
    },
    "general trash": {
        "vn_name": "Rác sinh hoạt thông thường",
        "type": "Rác Không Tái Chế",
        "group_key": "general",
        "icon": "🗑️",
        "icon_key": "trash-2",
        "badge_color": "#52525b",
        "bin_color": "Thùng rác còn lại (Màu Xám / Cam)",
        "disposal": "Kiểm tra lại xem có thể tách riêng nhựa, giấy, kim loại hoặc hữu cơ hay không. Nếu bị bẩn nặng hoặc không tái chế được, buộc kín túi và bỏ vào thùng rác sinh hoạt còn lại.",
        "eco_tip": "Giảm thiểu rác thải không tái chế bằng cách ưu tiên sản phẩm dùng nhiều lần và hạn chế đồ dùng một lần.",
    },
    "glass waste": {
        "vn_name": "Thủy tinh (Chai / Lọ)",
        "type": "Rác Tái Chế",
        "group_key": "recyclable",
        "icon": "🍾",
        "icon_key": "wine",
        "badge_color": "#0284c7",
        "bin_color": "Thùng rác tái chế (Màu Xanh dương)",
        "disposal": "Tráng sạch cặn bên trong, tháo nắp kim loại hoặc nhựa. Nếu thủy tinh bị vỡ, hãy gói kỹ bằng nhiều lớp giấy báo, ghi chú 'Thủy tinh vỡ' để đảm bảo an toàn cho nhân viên thu gom.",
        "eco_tip": "Thủy tinh có thể tái chế vô hạn lần mà không làm giảm chất lượng hay độ tinh khiết.",
    },
    "light bulbs": {
        "vn_name": "Bóng đèn hỏng / vỡ",
        "type": "Rác Nguy Hại",
        "group_key": "hazardous",
        "icon": "💡",
        "icon_key": "lightbulb",
        "badge_color": "#c2410c",
        "bin_color": "Thùng rác nguy hại (Màu Đỏ / Điểm thu gom chuyên dụng)",
        "disposal": "Đặc biệt cẩn thận với bóng đèn huỳnh quang và đèn compact vì có chứa thủy ngân. Bọc kỹ trong hộp/giấy dày để tránh vỡ và giao cho điểm thu gom rác nguy hại.",
        "eco_tip": "Bóng đèn LED bền hơn gấp nhiều lần, tiết kiệm điện và ít chứa chất độc hại hơn bóng đèn huỳnh quang.",
    },
    "metal waste": {
        "vn_name": "Kim loại (Vỏ lon / Sắt thép)",
        "type": "Rác Tái Chế",
        "group_key": "recyclable",
        "icon": "🥫",
        "icon_key": "cylinder",
        "badge_color": "#0f766e",
        "bin_color": "Thùng rác tái chế (Màu Xanh dương)",
        "disposal": "Đổ hết chất lỏng, tráng sơ qua nước để tránh mùi hôi và bóp dẹt vỏ lon nhằm tiết kiệm diện tích. Bỏ vào thùng rác tái chế hoặc chuyển cho đơn vị thu mua phế liệu.",
        "eco_tip": "Tái chế lon nhôm tiết kiệm tới 95% năng lượng so với việc sản xuất nhôm mới từ quặng bauxite.",
    },
    "organic waste": {
        "vn_name": "Rác Hữu cơ (Thức ăn / Thực vật)",
        "type": "Rác Hữu Cơ",
        "group_key": "organic",
        "icon": "🍃",
        "icon_key": "leaf",
        "badge_color": "#15803d",
        "bin_color": "Thùng rác hữu cơ (Màu Xanh lá)",
        "disposal": "Loại bỏ bao bì nhựa, túi nilon hoặc dây buộc trước khi bỏ vào thùng rác hữu cơ. Bạn có thể tận dụng để ủ phân compost tại nhà bón cho cây trồng.",
        "eco_tip": "Phân loại và ủ rác hữu cơ đúng cách giúp giảm khí mê-tan phát sinh tại các bãi chôn lấp.",
    },
    "paper waste": {
        "vn_name": "Giấy vụn / Báo / Tài liệu",
        "type": "Rác Tái Chế",
        "group_key": "recyclable",
        "icon": "📄",
        "icon_key": "file-text",
        "badge_color": "#1d4ed8",
        "bin_color": "Thùng rác tái chế (Màu Xanh dương)",
        "disposal": "Giữ giấy khô ráo, không dính dầu mỡ hay thức ăn (giấy dính dầu mỡ hoặc hóa đơn nhiệt nên bỏ vào rác thông thường). Xếp gọn và bỏ vào thùng rác tái chế.",
        "eco_tip": "Tái chế giấy giúp giảm gần một nửa lượng nước sử dụng và hạn chế chặt phá rừng tự nhiên.",
    },
    "plastic waste": {
        "vn_name": "Nhựa (Chai / Lọ / Túi)",
        "type": "Rác Tái Chế",
        "group_key": "recyclable",
        "icon": "🧴",
        "icon_key": "milk",
        "badge_color": "#0e7490",
        "bin_color": "Thùng rác tái chế (Màu Xanh dương)",
        "disposal": "Đổ sạch nước, tráng nhẹ, ép dẹt chai nhựa và vặn lại nắp nếu cùng nhóm tái chế. Bỏ vào thùng rác tái chế; hạn chế tái chế các loại nhựa quá bẩn dính dầu mỡ.",
        "eco_tip": "Một chai nhựa PET có thể mất khoảng 450 năm để phân hủy; hãy ưu tiên mang theo bình nước cá nhân.",
    },
    "textile waste": {
        "vn_name": "Vải / Quần áo / Giày dép",
        "type": "Rác Vải & Tái Sử Dụng",
        "group_key": "textile",
        "icon": "👕",
        "icon_key": "shirt",
        "badge_color": "#9d174d",
        "bin_color": "Điểm thu gom quần áo cũ / Thùng tái sử dụng (Màu Hồng / Tím nhạt)",
        "disposal": "Giặt sạch và phân loại: đồ còn tốt nên quyên góp hoặc tái sử dụng; đồ rách hỏng có thể dùng làm giẻ lau hoặc gửi đến điểm tái chế sợi vải.",
        "eco_tip": "Ngành thời trang tiêu tốn lượng nước khổng lồ; kéo dài vòng đời quần áo thêm 9 tháng giúp giảm 20–30% dấu chân carbon.",
    },
    "unknown": {
        "vn_name": "Chưa xác định",
        "type": "N/A",
        "group_key": "unknown",
        "icon": "❓",
        "icon_key": "help-circle",
        "badge_color": "#64748b",
        "bin_color": "Kiểm tra thủ công trước khi bỏ",
        "disposal": "Hệ thống chưa nhận diện chắc chắn vật thể này. Hãy chụp rõ hơn trên nền sáng, đơn giản và kiểm tra nhãn tái chế trên sản phẩm.",
        "eco_tip": "Khi phân vân, việc giữ vật thể sạch và khô sẽ giúp quá trình phân loại thủ công dễ dàng hơn.",
    },
}


class WasteExpert:
    """Maps predicted English class labels to structured Vietnamese recycling guidance."""

    def __init__(self) -> None:
        self.knowledge_base = WASTE_KNOWLEDGE_BASE

    def consult(self, label_en: str) -> dict[str, Any]:
        canonical = label_en if label_en in self.knowledge_base else normalize_raw_label(label_en)
        key = canonical if canonical in self.knowledge_base else "unknown"
        info = self.knowledge_base[key]
        return {
            "label_en": key,
            "name": info["vn_name"],
            "vn_name": info["vn_name"],
            "type": info["type"],
            "group_key": info["group_key"],
            "icon": info["icon"],
            "icon_key": info.get("icon_key", "help-circle"),
            "badge_color": info["badge_color"],
            "bin_color": info["bin_color"],
            "disposal": info["disposal"],
            "eco_tip": info["eco_tip"],
        }

    def all_entries(self) -> list[dict[str, Any]]:
        return [self.consult(cls_name) for cls_name in CANONICAL_CLASSES]
