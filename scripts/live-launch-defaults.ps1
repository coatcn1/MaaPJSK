# 开发版和便携版共用已验证的演出默认项。显式 0 在重启时保留单项回退。
$liveDefaults = @(
    'MAAPJSK_SUS_EASING_DIRECTION_GUARD'
    'MAAPJSK_NONJUDGEMENT_SLIDE_GUARD'
    'MAAPJSK_TRACE_CONTACT_CHAIN_GUARD'
    'MAAPJSK_STANDALONE_FLICK_GUARD'
    'MAAPJSK_COOPERATIVE_TITLE_GRAYSCALE'
    'MAAPJSK_SHARED_COVER_OPENING_IDENTITY'
    'MAAPJSK_GOLD_TAP_PAIR_GUARD'
    'MAAPJSK_GOLD_TAP_SINGLE_FOLLOWER_GUARD'
    'MAAPJSK_GOLD_TAP_BLUE_CONTEXT_GUARD'
    'MAAPJSK_TAP_FIT_OUTLIER_GUARD'
)
foreach ($name in $liveDefaults) {
    if ([Environment]::GetEnvironmentVariable($name, 'Process') -ne '0') {
        [Environment]::SetEnvironmentVariable($name, '1', 'Process')
    }
}
