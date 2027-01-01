import android.app.UiAutomation;
import android.graphics.Rect;
import android.view.Display;
import android.view.accessibility.AccessibilityNodeInfo;
import java.io.File;
import java.util.concurrent.TimeoutException;

public final class AdWindowDump {
    public static void main(String[] args) throws Exception {
        // 复用模拟器系统的 UI Automator。仅导出当前游戏窗口，不安装应用或发送输入。
        Class<?> bridge = Class.forName("com.android.uiautomator.core.UiAutomationShellWrapper");
        Object session = bridge.getConstructor().newInstance();
        bridge.getMethod("connect").invoke(session);
        try {
            bridge.getMethod("setCompressedLayoutHierarchy", boolean.class).invoke(session, false);
            UiAutomation ui = (UiAutomation) bridge.getMethod("getUiAutomation").invoke(session);
            try {
                ui.waitForIdle(150, 500);
            } catch (TimeoutException busy) {
                // 动画可能一直有事件，控件能否操作仍由主机通过连续三次新读取判定。
            }
            AccessibilityNodeInfo root = ui.getRootInActiveWindow();
            if (root == null || !"com.sega.pjsekai".equals(String.valueOf(root.getPackageName()))) return;
            Rect box = new Rect();
            root.getBoundsInScreen(box);
            if (box.left != 0 || box.top != 0 ||
                    !(box.right == 1280 && box.bottom == 720 || box.right == 720 && box.bottom == 1280)) return;
            Class<?> manager = Class.forName("android.hardware.display.DisplayManagerGlobal");
            Object displays = manager.getMethod("getInstance").invoke(null);
            Display display = (Display) manager.getMethod("getRealDisplay", int.class).invoke(displays, 0);
            Class.forName("com.android.uiautomator.core.AccessibilityNodeInfoDumper")
                    .getMethod("dumpWindowToFile", AccessibilityNodeInfo.class, File.class,
                               int.class, int.class, int.class)
                    .invoke(null, root, new File(args[0]), display.getRotation(), box.right, box.bottom);
        } finally {
            bridge.getMethod("disconnect").invoke(session);
        }
    }
}
